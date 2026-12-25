"""Can someone else tell what the drawing is? CLIP ViT-L/14 (MIT), which took no part in training, picks the
animal in each drawing among 10: the right one and 9 drawn at random, the same 9 for every method.

    python evaluate.py texts --data DRAWINGS UNSEEN --out TEXTS            # two lists of held-back descriptions
    python evaluate.py score --texts TEXTS/tune.jsonl --ckpt best.pt --guidance 1 2 3 4 --out OUT_TUNE
    python evaluate.py score --texts TEXTS/test.jsonl --ckpt best.pt --guidance BEST --data DRAWINGS UNSEEN \\
                             --join 0 --tries 8 --set "traced picture=FOLDER1,FOLDER2" --out OUT_TEST

Choose the settings on tune.jsonl and report test.jsonl, or the choice flatters the model. Every method gives one
drawing for each text: its first, or with "best of" the one that SigLIP 2 (pick.py) prefers. Methods:
  model     the trained artist, at each guidance, gap closing and number of tries given
  nearest   rival 1: the training drawing whose description is closest to the text, among all of them and among those
            of the same animal, which is what a lookup in the program would do
  --set     rival 2 or any other: a folder in the shared format; a text it has no drawing for counts as wrong
  real      the ceiling: the held-back drawings themselves, over the texts that have one
Seen animals with new descriptions and unseen animals are reported apart.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from net import Words, join, load, loose, sample  # sets the import path for the lines below
from animals import ANIMALS, UNSEEN, article, descriptions
from data import draw  # ../artist
from pick import Picker
from train import Drawings, barred, sheet

GROUP = {"new": "seen animal, new description", "unseen": "unseen animal", None: "description trained on"}


class Judge:
    def __init__(self, device, name="openai/clip-vit-large-patch14"):
        from transformers import AutoTokenizer, CLIPModel
        self.net = CLIPModel.from_pretrained(name, use_safetensors=True, dtype=torch.float32).eval().requires_grad_(False).to(device)
        self.names, self.device = list(ANIMALS), device
        t = AutoTokenizer.from_pretrained(name)([f"a line drawing of {article(a)}" for a in self.names], padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            self.text = F.normalize(self.net.text_projection(self.net.text_model(**t).pooler_output), dim=-1)
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(3, 1, 1)

    @torch.no_grad()
    def look(self, pages):
        """Pages (B, 224, 224) uint8 -> how well each of the 120 animals fits (B, 120)."""
        out = []
        for p in torch.from_numpy(np.stack(pages)).split(32):
            x = (p.to(self.device).float()[:, None] / 255 - self.mean) / self.std
            out.append((F.normalize(self.net.visual_projection(self.net.vision_model(pixel_values=x).pooler_output), dim=-1) @ self.text.T).cpu())
        return torch.cat(out)

    def right(self, ctrl, n, items, seed=0):
        """Whether the right animal beats the 9 others, for each drawing. An empty page is wrong."""
        full = [i for i in range(len(items)) if n[i]]
        out = np.zeros(len(items))
        if full:
            fit = self.look([draw(ctrl[i][:int(n[i])]) for i in full])
            for f, i in zip(fit, full):
                name = items[i]["animal"]
                others = random.Random(f"{seed} {items[i]['text']}").sample([a for a in self.names if a != name], 9)
                out[i] = f[self.names.index(name)] > max(f[self.names.index(a)] for a in others)
        return out


# ---------------------------------------------------------------- methods: texts -> strokes (N, 32, 4, 2), counts (N,)
def by_model(ckpt, texts, guidance, device, seed=0, tries=1):
    """The first `tries` sketches of each text: a list of (strokes (N, 32, 4, 2), counts (N,))."""
    model, name = load(ckpt, device)
    enc, every = Words(name).to(device), []
    feats = [enc(texts[i:i + 128]) for i in range(0, len(texts), 128)]
    for k in range(tries):
        out = [sample(model, f, guidance=guidance, gen=torch.Generator(device).manual_seed(seed + 128 * i + 100_003 * k)) for i, f in enumerate(feats)]
        every.append((torch.cat([c.cpu() for c, _ in out]), torch.cat([n.cpu() for _, n in out])))
    return every


def best_of(every, texts, picker):
    """The sketch of each text that the picker likes best."""
    best = torch.stack([picker.fit(list(zip(c, n)), texts) for c, n in every]).argmax(0).tolist()
    return torch.stack([every[k][0][i] for i, k in enumerate(best)]), torch.stack([every[k][1][i] for i, k in enumerate(best)])


def by_nearest(train, items, device, encoder="google/flan-t5-base"):
    """The training drawing with the closest description, among all, and among those of the same animal if there are any.
    The first alone would be too easy a rival: to T5 "a sitting corgi" can be closer to "a sitting cat" than to "a corgi"."""
    enc = Words(encoder).to(device)

    def mean(texts):
        out = []
        for i in range(0, len(texts), 256):
            h, real = enc(texts[i:i + 256])
            out.append(F.normalize(h.sum(1) / real.sum(1, keepdim=True), dim=-1))
        return torch.cat(out)
    first = {}
    for i, it in enumerate(train.items):
        first.setdefault((it["animal"], it["text"]), i)
    near = mean([it["text"] for it in items]) @ mean([text for _, text in first]).T
    same = torch.tensor([[animal == it["animal"] for animal, _ in first] for it in items], device=device)
    near_same = near - 9.0 * (~same & same.any(1, keepdim=True))
    at = torch.tensor(list(first.values()))
    return [(train.ctrl[i], train.n[i]) for i in (at[n.argmax(1).cpu()] for n in (near, near_same))]


def by_set(d, items):
    """The drawings of a prepared set for these texts; none where it has none."""
    at = {}
    for i, it in enumerate(d.items):
        at.setdefault((it["animal"], it["text"]), i)
    ctrl, n = torch.zeros(len(items), *d.ctrl.shape[1:]), torch.zeros(len(items), dtype=torch.long)
    for j, it in enumerate(items):
        i = at.get((it["animal"], it["text"]))
        if i is not None:
            ctrl[j], n[j] = d.ctrl[i], d.n[i]
    return ctrl, n


# ---------------------------------------------------------------- numbers
def resample(x, animals, rounds=4000):
    """Means of x with whole animals drawn again and again: drawings of one animal succeed or fail together."""
    rng, a = np.random.default_rng(0), np.array(animals)
    k = np.unique(a)
    total, count = np.array([x[a == u].sum() for u in k]), np.array([(a == u).sum() for u in k])
    pick = rng.integers(len(k), size=(rounds, len(k)))
    return np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])


def interval(x, animals):
    """95% interval of a share: the wider ends of Wilson's, which knows how few drawings there are, and
    of resampled animals, which knows how much animals differ."""
    n, p, z = len(x), x.mean(), 1.96
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    lo, hi = resample(x, animals)
    return min(lo, mid - half), max(hi, mid + half)


def make_texts(a):
    """Held-back descriptions that have a real drawing in the set, as evenly over the animals as they allow."""
    _, new, unseen = Drawings.read(*a.data).split()
    lists = {"tune": [], "test": []}
    for d in (new, unseen):
        pools, seen = {"tune": {}, "test": {}}, {}
        items = [d.items[i] for i in random.Random(0).sample(range(len(d)), len(d))]
        if d is unseen and len(d):  # an unseen animal of which no picture could be traced is asked for all the same
            items += [dict(animal=a, text=t, source="flux", id=f"none_{k}_{a}") for a in sorted(set(UNSEEN) - {it["animal"] for it in items}) for k, t in enumerate(descriptions(a, 40, 0))]
        for it in items:
            mine = seen.setdefault(it["animal"], set())
            if it["text"] not in mine:  # an animal's descriptions go to the two lists in turn
                pools["tune" if len(mine) % 2 else "test"].setdefault(it["animal"], []).append(it)
                mine.add(it["text"])
        for which, pool in pools.items():
            got = []
            while len(got) < a.size and any(pool.values()):
                for name in sorted(pool):
                    if pool[name] and len(got) < a.size:
                        got.append(pool[name].pop())
            lists[which] += got
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for which, items in lists.items():
        (Path(a.out) / f"{which}.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
        print(f"{which}: {sum(barred(it) == 'new' for it in items)} new descriptions, {sum(barred(it) == 'unseen' for it in items)} of unseen animals")


def score(a):
    items = [json.loads(s) for s in Path(a.texts).read_text().splitlines()]
    odd = {it["animal"] for it in items} - set(ANIMALS)
    if odd:
        raise SystemExit(f"not among the 120 animals: {sorted(odd)}")
    texts, group = [it["text"] for it in items], [barred(it) for it in items]
    got, picker = {}, None  # method -> strokes, counts
    for g in a.guidance if a.ckpt else []:
        raw = by_model(a.ckpt, texts, g, a.device, tries=max(a.tries))
        for reach in a.join:
            every = [join(c, n, reach) if reach else (c, n) for c, n in raw]
            for tries in a.tries:
                if tries > 1 and picker is None:
                    picker = Picker(a.device)
                name = f"model, guidance {g:g}" + (f", join {reach:g}" if reach else "") + (f", best of {tries}" if tries > 1 else "")
                got[name] = best_of(every[:tries], texts, picker) if tries > 1 else every[0]
    if a.data:
        train, new, unseen = Drawings.read(*a.data).split()
        got["nearest"], got["nearest, same animal"] = by_nearest(train, items, a.device)
        real = Drawings(new.items + unseen.items, torch.cat([new.ctrl, unseen.ctrl]), torch.cat([new.n, unseen.n]))
        got["real"] = by_set(real, items)
    for s in a.set:
        name, _, roots = s.partition("=")
        every = [by_set(Drawings.read(root), items) for root in roots.split(",")]
        got[name] = every[0]
        if len(every) > 1:
            picker = picker or Picker(a.device)
            got[f"{name}, best of {len(every)}"] = best_of(every, texts, picker)
    judge = Judge(a.device)
    right = {m: judge.right(c, n, items) for m, (c, n) in got.items()}
    ends = {m: loose(c.float(), n) for m, (c, n) in got.items()}
    out, first = {}, next(iter(got))
    for g, title in GROUP.items():
        if g not in group:
            continue
        print(f"\n{title}: {group.count(g)} texts, {len({it['animal'] for it, k in zip(items, group) if k == g})} animals (chance: 10%)")
        for m, (_, n) in got.items():
            i = np.array([j for j, k in enumerate(group) if k == g and (m != "real" or n[j] > 0)], int)
            if not len(i):
                continue
            names, x = [items[j]["animal"] for j in i], right[m][i]
            lo, hi = interval(x, names)
            row = dict(right=round(x.mean(), 4), low=round(lo, 4), high=round(hi, 4), texts=len(i), empty=int((n[i] == 0).sum()),
                       strokes=round(float(n[i].float().mean()), 1), loose=round(float(ends[m][i].mean()), 4))
            line = f"  {m:40s} {100 * x.mean():5.1f}%  (95%: {100 * lo:.1f} to {100 * hi:.1f})  {100 * row['loose']:.0f}% loose ends, {row['strokes']} strokes, {row['empty']} empty, {len(i)} texts"
            if m != first:
                lo, hi = resample(right[first][i] - x, names)
                row["first_minus_this"] = [round(v, 4) for v in ((right[first][i] - x).mean(), lo, hi)]
                line += f";  {first} minus this: {100 * (right[first][i] - x).mean():+.1f} points ({100 * lo:+.1f} to {100 * hi:+.1f})"
            out.setdefault(title, {})[m] = row
            print(line)
    dir_ = Path(a.out)
    dir_.mkdir(parents=True, exist_ok=True)
    each = [dict(it, group=GROUP[k], right={m: bool(r[j]) for m, r in right.items()}) for j, (it, k) in enumerate(zip(items, group))]
    (dir_ / "scores.json").write_text(json.dumps(dict(args={k: v for k, v in vars(a).items() if k != "run"}, summary=out, each=each), indent=1))
    np.savez_compressed(dir_ / "drawings.npz", methods=np.array(list(got)), n=np.stack([n.numpy() for _, n in got.values()]), ctrl=np.stack([c.float().numpy() for c, _ in got.values()]))
    show = [j for g in GROUP for j in [j for j, k in enumerate(group) if k == g][:12]]
    sheet(dir_ / "sheet.png", list(got), [(texts[j], [(c[j], n[j]) for c, n in got.values()]) for j in show])
    print(f"\n{dir_ / 'scores.json'}, {dir_ / 'sheet.png'}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("texts")
    p.add_argument("--data", nargs="+", required=True, help="as below")
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=432, help="texts in each group of each list")
    p.set_defaults(run=make_texts)
    p = sub.add_parser("score")
    p.add_argument("--texts", required=True, help='JSON lines with "animal" and "text"')
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt")
    p.add_argument("--guidance", type=float, nargs="+", default=[1.0])
    p.add_argument("--join", type=float, nargs="+", default=[0.0], help="close gaps up to this many mm; several values are compared")
    p.add_argument("--tries", type=int, nargs="+", default=[1], help="sketches per text, of which SigLIP 2 picks one; several values are compared")
    p.add_argument("--data", nargs="+", help="the set trained on, its held-back drawings included, and any set of unseen animals")
    p.add_argument("--set", action="append", default=[], metavar="NAME=FOLDER[,FOLDER...]", help="several folders: the first alone, and the best of all by the same picker")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    p.set_defaults(run=score)
    a = ap.parse_args(argv)
    if a.run is score and not (a.ckpt or a.data or a.set):
        ap.error("nothing to score: give --ckpt, --data or --set")
    a.run(a)


if __name__ == "__main__":
    main()
