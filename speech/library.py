"""The method that won the test of 25 Dec: look up a finished drawing of the same animal whose description shares the most words with the request.

    python library.py build ../runs/speech/final/{drawings,more,unseen} --checks ../runs/speech/final/checks.tar --out ../runs/speech/library.npz
    python library.py find "a sleeping corgi" --n 8
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import math
import re
import tarfile
from pathlib import Path

import numpy as np

from animals import POSES

UNIT = 16000     # strokes are kept as 16-bit numbers of 1/16000; control points reach 1.5, past the edge of the page
FILE = Path(__file__).resolve().parent.parent / "runs/speech/library.npz"
SAME = {"asleep": "sleep", "nap": "sleep", "napp": "sleep", "rest": "rest", "lie": "lying", "lay": "lying", "laying": "lying", "sat": "sit", "ran": "run", "swam": "swim", "stood": "stand",
        "little": "small", "tiny": "small", "large": "big", "huge": "big", "giant": "big", "fat": "chubby", "round": "round", "fuzzy": "fluffy", "furry": "fluffy", "thin": "skinny",
        "young": "baby", "sideway": "side", "frontal": "front", "upright": "stand", "leap": "jump", "gallop": "run", "ear": "ear"}
DULL = set("a an the of on in its it with and to from my me one that is are at for seen looking out up".split()) - {"looking"}


def words(text):
    """Content words, brought to one form: "sleeping", "asleep" and "sleeps" are the same word."""
    out = set()
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in DULL:
            continue
        for end in ("ing", "ies", "es", "s"):
            if w.endswith(end) and len(w) - len(end) >= 3 and w not in ("lying", "bulldogs"):
                w = w[: -len(end)] + ("y" if end == "ies" else "")
                break
        if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "sl":   # running -> runn -> run
            w = w[:-1]
        out.add(SAME.get(w, w))
    return out


POSE = set().union(*(words(p) for v in POSES.values() for p in v))   # they shape a drawing most
MOOD = {"cute", "happy", "sleepy", "old", "baby", "small", "big", "chubby", "skinny", "fluffy"}


class Library:
    def __init__(self, items, ctrl, n):
        self.items, self.ctrl, self.n, self.of = items, ctrl, n, collections.defaultdict(list)
        self.words = [words(it["text"]) for it in items]
        for i, it in enumerate(items):
            self.of[it["animal"]].append(i)

    @classmethod
    def load(cls, file=FILE):
        d = np.load(file)
        return cls([dict(animal=a, text=t) for a, t in zip(d["animal"].tolist(), d["text"].tolist())], d["ctrl"], d["n"])

    def find(self, text, animal, n=8):
        """The n drawings of this animal that fit the words best, best first. Rare words count more than common ones; a word in the
        drawing's description that nobody asked for counts against it, a third as much."""
        own = self.of.get(animal, [])
        if not own:
            return []
        many = collections.Counter(w for i in own for w in self.words[i])
        worth = lambda w: math.log(1 + len(own) / (1 + many[w])) * (3 if w in POSE else 0.5 if w in MOOD else 1)
        ask = words(text)
        score = {i: sum(worth(w) for w in ask & self.words[i]) - sum(worth(w) for w in self.words[i] - ask) / 3 for i in own}
        return sorted(own, key=lambda i: -score[i])[:n]

    def drawing(self, i):
        c = self.ctrl[i][: int(self.n[i])]
        return c.astype(np.float32) / UNIT if c.dtype == np.int16 else np.asarray(c, np.float32)


NECK = {"horse", "camel", "llama", "alpaca", "donkey", "giraffe", "deer", "goat", "sheep"}


def two_heads(ctrl):
    """A neck at each end: the outline is high left and right with a dip between, and its upper part is nearly its own mirror image.
    Only for animals with a neck, seen from the side. Limits set by eye on 25 Dec; a few good drawings go too."""
    import net  # noqa: F401  (sets the import path for the next line)
    from data import curve
    p = curve(ctrl).reshape(-1, 2)
    lo, hi = p.min(0), p.max(0)
    w, h = hi - lo
    if w < 0.8 * h:
        return False
    k = np.minimum((p[:, 0] - lo[0]) / w * 20, 19).astype(int)
    top = np.array([(hi[1] - p[k == b, 1].min()) / h if (k == b).any() else np.nan for b in range(20)])
    if min(np.nanmax(top[:6]), np.nanmax(top[14:])) - np.nanmin(top[5:15]) < 0.08:
        return False
    q = (p - [(lo[0] + hi[0]) / 2, lo[1]])[::4]
    up = q[q[:, 1] < 0.45 * h]
    off = 120 * np.linalg.norm(up[:, None] - (q * [-1, 1])[None], axis=-1).min(1).mean()
    return bool(2.0 <= off <= 4.2)


def build(sets, checks, out):
    """Everything traced, but only pictures whose animal came first of 120 in check.py."""
    rank = {}
    if checks:
        with tarfile.open(checks) as t:
            rank = {c["id"]: c["rank"] for c in map(json.loads, io.TextIOWrapper(t.extractfile("check.jsonl")))}
    items, ctrl, n, dropped = [], [], [], 0
    for root in map(Path, sets):
        it = [json.loads(s) for s in open(root / "items.jsonl")]
        keep = [i for i, x in enumerate(it) if root.name != "drawings" or rank.get(x["id"], 1) == 1]
        c, count = np.load(root / "strokes.npy", mmap_mode="r"), np.load(root / "n.npy")
        both = {i for i in keep if it[i]["animal"] in NECK and "front" not in it[i]["text"] and two_heads(c[i][: count[i]])}
        dropped += len(both)
        keep = [i for i in keep if i not in both]
        items += [it[i] for i in keep]
        c = np.asarray(c[keep]) * (np.arange(c.shape[1])[None] < count[keep][:, None]).reshape(len(keep), -1, *[1] * (c.ndim - 2))
        if np.abs(c).max() * UNIT > 32767:
            raise SystemExit(f"{root} has a number too large to store: {np.abs(c).max():.2f}")
        ctrl.append(np.round(c * UNIT).astype(np.int16))
        n.append(count[keep])
    np.savez_compressed(out, ctrl=np.concatenate(ctrl), n=np.concatenate(n).astype(np.int8), animal=np.array([x["animal"] for x in items]), text=np.array([x["text"] for x in items]))
    c = collections.Counter(x["animal"] for x in items)
    print(f"{dropped} dropped for a head at each end")
    print(f"{len(items)} drawings of {len(c)} animals, {Path(out).stat().st_size / 1e6:.0f} MB; fewest: {c.most_common()[:-6:-1]}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("build")
    p.add_argument("sets", nargs="+")
    p.add_argument("--checks")
    p.add_argument("--out", default=str(FILE))
    p = sub.add_parser("find")
    p.add_argument("text")
    p.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    if a.what == "build":
        return build(a.sets, a.checks, a.out)
    from listen import understand
    lib, u = Library.load(), understand(a.text)
    print(u, *(lib.items[i]["text"] for i in lib.find(u["want"], u["animal"], a.n)), sep="\n  ")


if __name__ == "__main__":
    main()
