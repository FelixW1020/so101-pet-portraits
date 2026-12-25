"""Train the text-to-strokes artist. Sets are folders in the format of FORMAT.md.

  smoke: python train.py --warm DOODLES --data DRAWINGS --steps 1000 --warm-steps 400 --save-every 500 --out ../runs/speech/smoke
  real:  python train.py --warm DOODLES --data DRAWINGS --out ../runs/speech/artist        (--resume to go on after a stop)

Defaults, for 36,000 drawings (120 animals, 300 each) of which about 29,000 may be trained on: 20,000 steps on doodles, then 60,000 on the
drawings with a tenth of doodles, 512 a step. That shows each drawing about 950 times, always mirrored, turned,
shrunk or shifted a little differently. SwiftSketch, the closest published work, showed its 15,000 sketches 850
times (400,000 steps of 32). Whether it is too much shows in the log: `new` is the loss on held-back descriptions
and `fit` the same loss on drawings trained on. best.pt keeps the weights where `new` was lowest.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from net import MARGIN, N_STROKES, TextArtist, Words, curve, direct, flow_loss, legal, line_distance, sample, slots
from animals import UNSEEN, article, held_back, names, say
from data import draw  # ../artist

WAYS = 8          # wordings made of each description
NAME_ONLY = 0.15  # share of samples that hear only "a dog", not the whole description
ALIAS = names()
WORD = re.compile(r"\b(?:" + "|".join(map(re.escape, ALIAS)) + r")(?=s?\b)", re.I)  # longest first: "leopard gecko" is no leopard
SIDE = re.compile(r"\b(?:left|right)(?:wards?)?\b", re.I)  # not "bright"


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", help="set of traced drawings; a second one of unseen animals is only watched, never trained on")
    ap.add_argument("--warm", help="set of doodles: all of the first steps, and a small share of the rest")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=80_000, help="in all, the doodle part included")
    ap.add_argument("--warm-steps", type=int, default=20_000)
    ap.add_argument("--doodles", type=float, default=0.1, help="share of doodles after the first part")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--warp", type=float, default=0.0, help="how strongly to distort drawings, 0 to 1")
    ap.add_argument("--joint", type=float, default=0.0, help="weight of the penalty for line ends that should meet and do not")
    ap.add_argument("--decay", type=float, default=0.01)
    ap.add_argument("--encoder", default="google/flan-t5-base", help="Hugging Face name or local folder")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--keep-every", type=int, default=0, help="also keep the weights of every so many steps, for evaluate.py to choose from")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from OUT/last.pt")
    a = ap.parse_args(argv)
    if not (a.data or a.warm):
        ap.error("give --data, --warm or both")
    a.warm_steps = 0 if not a.warm else a.steps if not a.data else a.warm_steps
    return a


# ---------------------------------------------------------------- data
def barred(item):
    """Why a drawing may not be trained on, or None. The text is read too, in case a label is wrong."""
    if item["animal"] in UNSEEN or any(ALIAS[w.lower()] in UNSEEN for w in WORD.findall(item["text"])):
        return "unseen"
    return "new" if held_back(item["text"]) else None


class Drawings:
    """A set, or the part of it given by `index`."""

    def __init__(self, items, ctrl, n):
        self.items, self.ctrl, self.n = items, ctrl, n

    @classmethod
    def read(cls, *roots):
        """One set, or several joined."""
        items, ctrl, n = [], [], []
        for root in map(Path, roots):
            it = [json.loads(s) for s in (root / "items.jsonl").read_text().splitlines()]
            c, k = np.load(root / "strokes.npy", mmap_mode="r"), np.load(root / "n.npy").astype(np.int64)
            if c.shape != (len(it), N_STROKES, 4, 2) or k.shape != (len(it),):
                raise SystemExit(f"{root}: {len(it)} items, strokes {c.shape}, n {k.shape}")
            ok = np.flatnonzero((k > 0) & (k <= N_STROKES))
            if len(ok) < len(k):
                print(f"{root}: {len(k) - len(ok)} drawings without strokes left out", flush=True)
            items += [it[i] for i in ok]
            ctrl.append(torch.from_numpy(np.array(c[ok], np.float32))), n.append(torch.from_numpy(k[ok]))
            if not torch.isfinite(ctrl[-1]).all():
                raise SystemExit(f"{root}: strokes.npy has missing numbers")
        return cls(items, torch.cat(ctrl), torch.cat(n))

    def __len__(self):
        return len(self.items)

    def part(self, index):
        return Drawings([self.items[i] for i in index], self.ctrl[index], self.n[index])

    def split(self):
        """-> what may be trained on, seen animals with new descriptions, unseen animals."""
        why = [barred(it) for it in self.items]
        return [self.part([i for i, w in enumerate(why) if w == k]) for k in (None, "new", "unseen")]


def refuse_held_back(items):
    """The last check before training, on the very items that will be used."""
    bad = [it for it in items if barred(it)]
    if bad:
        raise SystemExit(f"{len(bad)} held-back drawings among those to train on, e.g. {bad[0]}")


def wordings(item, rng):
    """WAYS ways to ask for the drawing, then WAYS that give only the animal's name."""
    kind = "a doodle of {}" if item["source"] == "quickdraw" else "{}"
    name = article(item["animal"])
    name = item["text"] if held_back(name) else name  # "a crow" is itself a held-back description
    return [say(kind.format(d), rng) for d in (item["text"], name) for _ in range(WAYS)]


class Phrases:
    """Every different wording, encoded once and kept on the device. Encoding a batch of texts takes about as
    much work as a training step, so doing it every step would halve the speed. Padding is not stored."""

    def __init__(self, enc, items, seed):
        rng, ids, rows, table, dev = random.Random(seed), {}, {}, [], enc.net.device
        self.row = []
        for it in items:
            key = (it["animal"], it["text"], it["source"] == "quickdraw")
            if key not in rows:
                rows[key] = len(table)
                table.append([ids.setdefault(s, len(ids)) for s in wordings(it, rng)])
            self.row.append(rows[key])
        texts = sorted(ids, key=len)  # like lengths together, so little padding is encoded
        bank, count = [], []
        for i in range(0, len(texts), 512):
            h, real = enc(texts[i:i + 512])
            bank.append(h[real].half()), count.append(real.sum(1))
        self.bank, self.count = torch.cat(bank), torch.cat(count)
        self.start = self.count.cumsum(0) - self.count
        place = torch.empty(len(ids), dtype=torch.long)
        place[[ids[s] for s in texts]] = torch.arange(len(ids))
        self.table = place[torch.tensor(table)].to(dev)
        self.row = torch.tensor(self.row, device=dev)
        self.pos = torch.arange(int(self.count.max()), device=dev)

    def batch(self, i):
        """Drawings i (B,) -> one wording each, as the network takes it."""
        B, dev = len(i), i.device
        way = torch.randint(WAYS, (B,), device=dev) + WAYS * (torch.rand(B, device=dev) < NAME_ONLY)
        k = self.table[self.row[i], way]
        real = self.pos < self.count[k][:, None]
        at = (self.start[k][:, None] + self.pos).clamp(max=len(self.bank) - 1)
        return self.bank[at].float() * real[..., None], real


def augment(ctrl, n, sided, warp=0.0):
    """Mirror (not when the text says left or right), turn by up to 10 degrees, shrink to 80-100% and shift by up to
    7 mm, inside the margin. Strokes that end up too small for the arm grow back to the smallest size, as the
    tracing does: eyes stay 5 mm across when the animal shrinks.
    warp > 0 also stretches and slants the drawing by up to 12% and bends it by smooth waves of about 2.5 mm (at warp 1). Every
    line end moves with the place it is at, so lines that met still meet."""
    B, dev, used = len(ctrl), ctrl.device, slots(n)[..., None, None]
    r = lambda *s: torch.rand(*s, device=dev)
    flip = torch.where((r(B) < 0.5) & ~sided, -1.0, 1.0)
    ang = math.radians(10) * (2 * r(B) - 1)
    cos, sin = torch.cos(ang), torch.sin(ang)
    R = torch.stack([torch.stack([cos * flip, -sin], -1), torch.stack([sin * flip, cos], -1)], -2)
    c = ctrl - 0.5
    if warp:
        wave = 9.4 * (r(B, 4, 2) - 0.5)                                          # up to 0.75 waves across the page, each way
        c = c + warp * 0.0104 * (torch.sin(torch.einsum("bnkj,bwj->bnkw", c, wave) + 6.2832 * r(B, 1, 1, 4))[..., None] * torch.randn(B, 1, 1, 4, 2, device=dev)).sum(-2)
        sx, sy, slant = (0.24 * warp * (r(B) - 0.5) for _ in range(3))
        R = R @ torch.stack([torch.stack([1 + sx, slant], -1), torch.stack([torch.zeros_like(sx), 1 + sy], -1)], -2)
    c = torch.einsum("bij,bnkj->bnki", R, c)
    p = curve(c)
    lo, hi = torch.where(used, p, 9.0).amin((1, 2)), torch.where(used, p, -9.0).amax((1, 2))
    s = torch.minimum(0.8 + 0.2 * r(B), (1 - 2 * MARGIN) / (hi - lo).amax(-1))[:, None]  # turned, it may need to shrink more
    lo, hi = MARGIN - 0.5 - lo * s, 0.5 - MARGIN - hi * s  # room to shift
    shift = torch.maximum(torch.minimum(0.06 * (2 * r(B, 2) - 1), hi), lo)
    return direct(legal(c * s[..., None, None] + shift[:, None, None] + 0.5)[0])


# ---------------------------------------------------------------- watching
def sheet(path, heads, rows, px=200):
    """A picture of drawings with their text: rows of (text, [(strokes, how many), ...])."""
    out = [np.full((26, px * len(heads), 3), 235, np.uint8)]
    for j, h in enumerate(heads):
        cv2.putText(out[0], h, (6 + j * px, 18), 0, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    for text, cells in rows:
        line = [draw(c[:int(n)].float().cpu(), px) if int(n) else np.full((px, px), 255, np.uint8) for c, n in cells]
        line = cv2.cvtColor(np.concatenate(line, 1), cv2.COLOR_GRAY2BGR)
        line[-1] = 200
        cv2.putText(line, text, (6, 14), 0, 0.42, (170, 60, 0), 1, cv2.LINE_AA)
        out.append(line)
    if len(out) % 2 == 0:
        out.append(np.full_like(out[1], 255))
    k = len(out) // 2
    cv2.imwrite(str(path), np.concatenate([np.concatenate([out[0], *out[1:k + 1]]), np.concatenate([out[0], *out[k + 1:]])], 1) if k else out[0])


@torch.no_grad()
def check(model, groups, path):
    """The loss of each group with noise that never changes, how near drawings come to their own reference and to
    another text's (a model that ignores the text scores the same on both), and a picture."""
    model.eval()
    row, rows = {}, []
    for name, (d, feats) in groups.items():
        dev, total = d.ctrl.device, 0.0
        for i in range(0, len(d), 256):
            s = slice(i, i + 256)
            for k in range(4):
                gen = torch.Generator(dev).manual_seed(1000 * k + i)
                total += len(d.n[s]) * flow_loss(model, [f[s] for f in feats], d.ctrl[s], d.n[s], 0, gen).item() / 4
        row[name] = round(total / len(d), 4)
        if name == "fit" and len(groups) > 1:
            continue
        m = min(64, len(d))
        ctrl, n, few = d.ctrl[:m], d.n[:m], [f[:m] for f in feats]
        draws = [sample(model, few, guidance=g, gen=torch.Generator(dev).manual_seed(0)) for g in (1, 3)]
        for g, (c, k) in zip((1, 3), draws):
            row[f"{name}_mm_g{g}"] = round(line_distance(c, k, ctrl, n).mean().item(), 2)
            row[f"{name}_other_mm_g{g}"] = round(line_distance(c, k, ctrl.roll(1, 0), n.roll(1)).mean().item(), 2)
        rows += [(f"{name}: {d.items[j]['text']}", [(ctrl[j], n[j]), *((c[j], k[j]) for c, k in draws)]) for j in range(min(6, m))]
    sheet(path, ["reference", "guidance 1", "guidance 3"], rows)
    model.train()
    return row


def compiled(model, *batch):
    """torch.compile if it works on this machine and gives the same loss and gradients, otherwise the plain model."""
    def grads(net):
        torch.nn.init.normal_(model.out.weight, std=0.02, generator=torch.Generator(batch[1].device).manual_seed(0))  # it starts at 0, which hides the rest
        model.zero_grad()
        flow_loss(net, *batch, gen=torch.Generator(batch[1].device).manual_seed(0)).backward()
        return torch.cat([p.grad.flatten() for p in model.parameters()])
    keep = copy.deepcopy(model.state_dict())
    try:
        fast = torch.compile(model)
        model.eval()  # no dropout, so the two can be compared
        a, b = grads(model), grads(fast)
        off = ((a - b).norm() / a.norm()).item()
        model.train()
        grads(fast)
        if not off < 0.05:  # bfloat16 rounds differently once operations are merged
            raise RuntimeError(f"gradients differ by {100 * off:.1f}%")
        print(f"torch.compile works, gradients within {100 * off:.2f}%", flush=True)
    except Exception as e:  # any failure at all: the plain model is only slower
        print(f"no torch.compile: {type(e).__name__}: {str(e)[:200]}", flush=True)
        fast = model
    model.load_state_dict(keep)
    model.zero_grad(set_to_none=True)
    model.train()
    return fast


def save(obj, path):
    """Through a temporary file, so that a stop halfway never leaves a broken checkpoint."""
    torch.save(obj, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)


def main(argv=None, stop=None):
    """`stop` ends the run after that step as a kill would; the test of --resume uses it."""
    a = parse(argv)
    out, dev = Path(a.out), a.device
    out.mkdir(parents=True, exist_ok=True)
    if (out / "last.pt").exists() and not a.resume:
        raise SystemExit(f"{out} already holds a run: add --resume or choose another folder")
    cuda = dev.startswith("cuda")
    random.seed(a.seed), torch.manual_seed(a.seed)

    # every drawing in one table: first the traced ones, then the doodles
    parts, sizes = {}, []
    for name, root in (("data", a.data), ("warm", a.warm and [a.warm])):
        parts[name] = Drawings.read(*root).split() if root else None
        sizes.append(len(parts[name][0]) if root else 0)
        if root:
            print(f"{' + '.join(root)}: {sizes[-1]} to train on, {len(parts[name][1])} with new descriptions, {len(parts[name][2])} of unseen animals", flush=True)
            if not sizes[-1]:
                raise SystemExit(f"nothing to train on in {' + '.join(root)}")
    use = [p[0] for p in parts.values() if p]
    train = Drawings(sum((p.items for p in use), []), torch.cat([p.ctrl for p in use]).to(dev), torch.cat([p.n for p in use]).to(dev))
    refuse_held_back(train.items)
    sided = torch.tensor([bool(SIDE.search(it["text"])) for it in train.items], device=dev)
    t0 = time.time()
    enc = Words(a.encoder).to(dev)
    text = Phrases(enc, train.items, a.seed)
    print(f"{len(text.count)} wordings encoded in {time.time() - t0:.0f} s, {text.bank.nbytes / 1e9:.2f} GB, at most {len(text.pos)} tokens; "
          f"{int(sided.sum())} drawings say left or right", flush=True)
    groups = {}
    for name, d in zip(("fit", "new", "unseen"), parts["data"] or parts["warm"]):
        if len(d):
            d = d.part(random.Random(0).sample(range(len(d)), min(1000, len(d))))
            texts = [("a doodle of " if it["source"] == "quickdraw" else "") + it["text"] for it in d.items]
            feats = [torch.cat(f) for f in zip(*(enc(texts[i:i + 256], "max_length") for i in range(0, len(d), 256)))]
            groups[name] = Drawings(d.items, d.ctrl.to(dev), d.n.to(dev)), feats
    width = enc.dim
    del enc

    model = TextArtist(width, a.dim, a.depth, max(1, a.dim // 64), a.drop).to(dev)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), a.lr, betas=(0.9, 0.99), weight_decay=a.decay, fused=cuda)
    warm_up = max(1, min(1000, a.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm_up) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps)))))
    start, best = 0, math.inf
    if a.resume and (out / "last.pt").exists():
        k = torch.load(out / "last.pt", map_location=dev, weights_only=True)
        model.load_state_dict(k["model"]), ema.load_state_dict(k["ema"]), opt.load_state_dict(k["opt"]), sched.load_state_dict(k["sched"])
        start, best = k["step"], k["best"]
        lines = [s for s in (out / "log.jsonl").read_text().splitlines() if json.loads(s)["step"] <= start]
        (out / "log.jsonl").write_text("".join(s + "\n" for s in lines))  # steps after the checkpoint are done again
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M trained weights, {dev}, from step {start} to {a.steps}", flush=True)

    def batch(step):
        few = a.batch if step <= a.warm_steps else round(a.doodles * a.batch) if a.warm else 0  # doodles in this batch
        pick = [torch.randint(m, (k,), device=dev) + o for m, k, o in ((sizes[0], a.batch - few, 0), (sizes[1], few, sizes[0])) if k]
        i = torch.cat(pick)
        return text.batch(i), augment(train.ctrl[i], train.n[i], sided[i], a.warp), train.n[i]

    net = model
    if cuda:
        torch.set_float32_matmul_precision("high")
        net = compiled(model, *batch(a.steps))
    log = open(out / "log.jsonl", "a")
    total, since, t0 = 0.0, start, time.time()
    for step in range(start + 1, a.steps + 1):
        torch.manual_seed(a.seed * 1_000_003 + step)  # chance depends only on the step, so a resumed run repeats exactly
        loss = flow_loss(net, *batch(step), joint=a.joint)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - min(a.ema, (step + 1) / (step + 10)))
        total += loss.detach()
        last = step % a.save_every == 0 or step == a.steps
        if step % a.log_every == 0 or last:
            row = dict(step=step, loss=round(float(total) / (step - since), 4), grad=round(float(grad), 3), lr=round(sched.get_last_lr()[0], 7),
                       steps_per_s=round((step - since) / (time.time() - t0), 2))
            if cuda:
                row["gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            if not (math.isfinite(row["loss"]) and math.isfinite(row["grad"])):
                raise SystemExit(f"stopped at step {step}: loss {row['loss']}, gradient {row['grad']}; last.pt, if there is one, is from before")
            if last:
                row |= check(ema, groups, out / f"eval_{step:06d}.png")
                small = dict(ema=ema.state_dict(), cfg=model.cfg, encoder=a.encoder, step=step)
                save(small, out / "artist.pt")
                if a.keep_every and step % a.keep_every == 0:
                    save(small, out / f"step_{step:06d}.pt")
                if "new" in row and step > (a.warm_steps if a.data else 0):
                    if row["new"] < best:
                        best = row["new"]
                        save(small, out / "best.pt")
                    elif row["new"] > 1.05 * best:
                        print(f"held-back loss is {100 * (row['new'] / best - 1):.0f}% above its lowest, which best.pt holds: overfitting", flush=True)
                save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, best=best), out / "last.pt")
            print(json.dumps(row), file=log, flush=True)
            print(row, flush=True)
            total, since, t0 = 0.0, step, time.time()
        if step == stop:
            return


if __name__ == "__main__":
    main()
