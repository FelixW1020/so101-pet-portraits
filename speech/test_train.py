"""Checks of net.py, train.py and evaluate.py on made-up drawings, in under a minute: python test_train.py"""
import contextlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import transformers

import net
import train
from net import MARGIN, TextArtist, Words, curve, direct, flow_loss, line_distance, load, sample, tidy
from animals import ANIMALS, UNSEEN, descriptions, held_back
from evaluate import by_nearest, by_set, interval

DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
MM = 1 / 120
good = True


def ok(name, passed, detail=""):
    global good
    good &= bool(passed)
    print(f"{'ok  ' if passed else 'FAIL'}  {name}  {detail}", flush=True)


def line(a, b):
    a, b = np.array(a, float), np.array(b, float)
    return np.stack([a + (b - a) * k / 3 for k in range(4)])


def ring(k, r, cx=0.5, cy=0.5):
    """A circle in k arcs."""
    out, h = [], 4 / 3 * math.tan(math.pi / 2 / k)
    for i in range(k):
        a, b = 2 * math.pi * i / k, 2 * math.pi * (i + 1) / k
        p, q = np.array([math.cos(a), math.sin(a)]), np.array([math.cos(b), math.sin(b)])
        out.append(np.stack([p, p + h * np.array([-p[1], p[0]]), q - h * np.array([-q[1], q[0]]), q]) * r + [cx, cy])
    return out


SHAPES = {  # a different figure, at a different height and with a different number of strokes, for each animal. Each is
    # its own mirror image, because training mirrors half of them
    "dog": ring(6, 0.16, 0.5, 0.25), "cat": [line((0.1, y), (0.9, y)) for y in np.linspace(0.75, 0.9, 4)],
    "horse": [line((x, 0.1), (x, 0.9)) for x in np.linspace(0.3, 0.7, 8)], "frog": ring(3, 0.14, 0.5, 0.75),
    "snail": [line((0.4, 0.4), (0.6, 0.6)), line((0.6, 0.4), (0.4, 0.6))],
    "owl": ring(5, 0.09, 0.2, 0.2) + ring(5, 0.09, 0.8, 0.2) + [line((0.1, 0.5), (0.9, 0.5))]}


def made_up(root, source, per=20):
    """A set in the shared format, with held-back descriptions and an unseen animal among the rest."""
    root.mkdir()
    rng, items, strokes, n = np.random.default_rng(0), [], [], []
    for name, shape in {**SHAPES, UNSEEN[1]: SHAPES["dog"]}.items():
        for k, text in enumerate(descriptions(name, per)):
            c = np.zeros((32, 4, 2), np.float32)
            c[:len(shape)] = np.stack(shape) * 0.96 + 0.02 + rng.normal(0, 0.004, 2)
            c[:len(shape)] = direct(torch.from_numpy(c[:len(shape)])).numpy()
            strokes.append(c), n.append(len(shape)), items.append(dict(animal=name, text=text, source=source, id=f"{name}{k}"))
    np.save(root / "strokes.npy", np.stack(strokes)), np.save(root / "n.npy", np.array(n, np.uint8))
    (root / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    return items


def within_limits(ctrl, n):
    """FORMAT.md's limits, measured on 400 points a stroke."""
    t = torch.linspace(0, 1, 400)
    b = torch.stack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3])
    for c, k in zip(ctrl.cpu(), n.tolist()):
        p = torch.einsum("skd,kt->std", c[:k], b)
        if c[k:].any() or (k and (p.min() < MARGIN - 1e-5 or p.max() > 1 - MARGIN + 1e-5 or p.diff(dim=1).norm(dim=-1).sum(1).min() < 8 * MM - 1e-5
                                  or (p.amax(1) - p.amin(1)).amax(1).min() < 5 * MM - 1e-5)):
            return False
    return True


def test_net(enc):
    torch.manual_seed(0)
    model = TextArtist(dim=128, depth=3, heads=2).to(DEV).eval()
    torch.nn.init.normal_(model.out.weight, std=0.1)  # it starts at zero, which would pass anything
    feats = enc(["a cat", "can you draw a chubby long-haired guinea pig standing on its hind legs"])
    x, t = torch.randn(2, 32, 9, device=DEV), torch.tensor([0.3, 0.7], device=DEV)
    y = model(x, t, feats)
    c, n = sample(model, feats, 4, 2.0, torch.Generator(DEV).manual_seed(0))
    ok("shapes", y.shape == (2, 32, 9) and c.shape == (2, 32, 4, 2) and n.shape == (2,), f"{feats[0].shape[1]} tokens")

    alone = enc(["a cat"])
    k = alone[0].shape[1]
    long = [torch.cat([alone[0], 50 * torch.randn(1, 20, 768, device=DEV)], 1), torch.cat([alone[1], torch.zeros(1, 20, dtype=bool, device=DEV)], 1)]
    junk = [torch.cat([alone[0], 50 * torch.randn(1, 20, 768, device=DEV)], 1), long[1]]
    ok("what padding holds changes nothing", torch.equal(model(x[:1], t[:1], long), model(x[:1], t[:1], junk)))
    # How much padding there is changes the shapes, and with them how CUDA's 16-bit sums round: up to 0.03 here, with no padding
    # read at all. So this one is asked in 32 bit, where only a real leak could show.
    half, net.half = net.half, lambda _: contextlib.nullcontext()
    ya, yl = model(x[:1], t[:1], alone), model(x[:1], t[:1], long)
    other = [alone[0].clone(), alone[1]]
    other[0][:, 0] += 1
    ok("padding changes nothing", (alone[0][0] - feats[0][0, :k]).abs().max() < 2e-3 and (ya - yl).abs().max() < 1e-4 and (ya - model(x[:1], t[:1], other)).abs().max() > 1e-3,
       f"encoder {(alone[0][0] - feats[0][0, :k]).abs().max():.1e}, network {(ya - yl).abs().max():.1e}")
    net.half = half

    ctrl, n = torch.rand(4, 32, 4, 2, device=DEV), torch.tensor([1, 9, 20, 32], device=DEV)
    f4, loss = [f[[0, 1, 0, 1]] for f in feats], lambda c: flow_loss(model, f4, c, n, 0, torch.Generator(DEV).manual_seed(1)).item()
    empty, used = ctrl.clone(), ctrl.clone()
    empty[0, 1:], empty[1, 9:], empty[2, 20:] = 7.0, float("nan"), -3.0
    used[2, 19] += 0.1
    ok("unused slots do not change the loss", loss(ctrl) == loss(empty) != loss(used), f"{loss(ctrl):.3f}, {loss(empty):.3f}, and {loss(used):.3f} for a used one")

    wild = 0.5 + 0.5 * torch.randn(500, 32, 1, 2, device=DEV) + torch.rand(500, 32, 1, 1, device=DEV) ** 3 * torch.randn(500, 32, 4, 2, device=DEV)
    c, n = tidy(wild, torch.rand(500, 32, device=DEV) < 0.7)
    marked = 0.5 + 0.1 * torch.eye(4, device=DEV)[:, :2].expand(1, 32, 4, 2) + torch.arange(32, device=DEV)[None, :, None, None] / 200
    m, k = tidy(marked, torch.arange(32, device=DEV)[None] % 3 == 1)
    first = curve(m[0, :int(k)]).mean((1, 2))
    ok("limits", within_limits(c, n) and k == 11 and (first.diff() > 0).all(), f"{n.float().mean():.1f} strokes kept of about 22; order kept")


def test_rules():
    item = lambda animal, text: dict(animal=animal, text=text)
    seen = [item(a, d) for a in ANIMALS if a not in UNSEEN for d in descriptions(a, 100)]
    ok("seen animals are not mistaken for unseen ones", all(train.barred(i) == ("new" if held_back(i["text"]) else None) for i in seen), f"{len(seen)} descriptions")
    text = next(d for d in descriptions("dog", 300) if held_back(d))
    bad = [item("goose", "a goose"), item("duck", "a duck beside a goose"), item("dog", text)]
    caught = 0
    for b in bad:
        try:
            train.refuse_held_back([i for i in seen if not held_back(i["text"])] + [b])
        except SystemExit:
            caught += 1
    ok("held-back items are refused", caught == 3 and train.barred(item("gecko", "a leopard gecko")) is None)

    sided = [bool(train.SIDE.search(s)) for s in ("a whale swimming to the left", "a Right-facing fox", "a bright parrot", "a cat looking back")]
    # corner strokes, so that a mirror image is told from a turn; one is only 8.4 mm long, so it has to grow back
    c = torch.zeros(1, 32, 4, 2)
    c[0, :3] = torch.tensor(np.stack([line((0.1, 0.1), (0.9, 0.1)), line((0.1, 0.1), (0.1, 0.9)), line((0.2, 0.2), (0.27, 0.2))]), dtype=torch.float32)
    c, n = c.repeat(4000, 1, 1, 1).to(DEV), torch.full((4000,), 3, device=DEV)
    fixed = torch.arange(4000, device=DEV) < 2000
    out = train.augment(c, n, fixed)
    mid = curve(out[:, :3]).mean(2) - curve(out[:, :3]).mean((1, 2))[:, None]
    mirrored = mid[:, 0, 0] < mid[:, 1, 0]
    ok("mirror rule", sided == [True, True, False, False] and not mirrored[:2000].any() and 900 < mirrored[2000:].sum() < 1100,
       f"{int(mirrored[:2000].sum())} of 2000 with left or right, {int(mirrored[2000:].sum())} of 2000 others")
    clean = torch.where(torch.arange(32, device=DEV)[None, :, None, None] < 3, out, 0)
    ok("augmented drawings stay within the limits", within_limits(clean, n) and (out[1:, 0] - out[:-1, 0]).abs().mean() > 0.01)


def test_train(tmp, enc):
    items = made_up(tmp / "drawings", "flux")
    made_up(tmp / "doodles", "quickdraw")
    small = ["--data", str(tmp / "drawings"), "--warm", str(tmp / "doodles"), "--dim", "128", "--depth", "3", "--drop", "0", "--batch", "64"]
    steps = 600
    t = time.time()
    train.main([*small, "--out", str(tmp / "run"), "--steps", str(steps), "--warm-steps", "60", "--lr", "2e-3", "--ema", "0.98", "--save-every", str(steps)])
    model, _ = load(tmp / "run" / "best.pt", DEV)
    d = train.Drawings.read(tmp / "drawings").split()[1]  # held-back descriptions
    pick = [next(i for i, it in enumerate(d.items) if it["animal"] == a) for a in SHAPES if any(it["animal"] == a for it in d.items)]
    d = d.part(pick)
    ctrl, n = d.ctrl.to(DEV), d.n.to(DEV)
    c, k = sample(model, enc([it["text"] for it in d.items]), 20, 1.0, torch.Generator(DEV).manual_seed(0))
    own = line_distance(c, k, ctrl, n)
    other = torch.stack([line_distance(c, k, ctrl.roll(s, 0), n.roll(s)) for s in range(1, len(pick))]).amin(0)
    ok("drawings follow the text", (own < other).all() and own.mean() < 0.5 * other.mean() and (k - n).abs().max() <= 1,
       f"{own.mean():.1f} mm from their own figure, {other.mean():.1f} mm from the nearest other; strokes {k.tolist()} for {n.tolist()}; {time.time() - t:.0f} s")
    ok("training left the held-back out", not any(train.barred(it) for it in train.Drawings.read(tmp / "drawings").split()[0].items) and sum(map(bool, map(train.barred, items))) > 20)

    tiny = [*small, "--steps", "30", "--warm-steps", "10", "--save-every", "15", "--log-every", "5"]
    train.main([*tiny, "--out", str(tmp / "whole")])
    train.main([*tiny, "--out", str(tmp / "halves")], stop=18)  # past the checkpoint, so three steps are done again
    try:
        train.main([*tiny, "--out", str(tmp / "halves")])
        refused = False
    except SystemExit:
        refused = True
    train.main([*tiny, "--out", str(tmp / "halves"), "--resume"])
    a, b = (torch.load(tmp / r / "last.pt", map_location="cpu", weights_only=True) for r in ("whole", "halves"))
    off = max((a[w][k] - b[w][k]).abs().max().item() for w in ("model", "ema") for k in a[w])
    logs = [[(r["step"], r["loss"]) for r in map(json.loads, (tmp / r / "log.jsonl").read_text().splitlines())] for r in ("whole", "halves")]
    ok("resuming equals not stopping", off < 1e-5 and refused and a["step"] == b["step"] == 30 and np.allclose(*logs, atol=2e-3), f"weights differ by at most {off:.1e}")


def test_evaluate(tmp):
    d = train.Drawings.read(tmp / "drawings").split()[0]
    ask = [dict(animal="dog", text="a cat"), dict(animal="horse", text="a horse sleeping"), dict(animal="goose", text="an owl flying")]
    (_, n), (_, same) = by_nearest(d, ask, DEV)
    count = lambda *names: [len(SHAPES[a]) for a in names]
    ok("nearest training drawing", n.tolist() == count("cat", "horse", "owl") and same.tolist() == count("dog", "horse", "owl"), f"strokes {n.tolist()} and {same.tolist()}")
    c, n = by_set(d, [d.items[5], dict(animal="cat", text="not in the set")])
    ok("prepared set", torch.equal(c[0], d.ctrl[5]) and n[1] == 0 and not c[1].any())
    x, names = np.r_[np.ones(60), np.zeros(40)], [f"animal {i // 10}" for i in range(100)]  # each animal all right or all wrong
    lo, hi = interval(x, names)
    ok("interval", lo < 0.4 and hi > 0.8 and interval(np.ones(50), names[:50])[0] < 0.94, f"60 of 100 in ten all-or-nothing animals: {lo:.2f} to {hi:.2f}")


if __name__ == "__main__":
    t0 = time.time()
    transformers.logging.set_verbosity_error(), transformers.logging.disable_progress_bar()
    words = Words().to(DEV)
    with tempfile.TemporaryDirectory() as folder:
        test_net(words)
        test_rules()
        test_train(Path(folder), words)
        test_evaluate(Path(folder))
    print(f"{'all passed' if good else 'FAILED'} on {DEV} in {time.time() - t0:.0f} s")
    sys.exit(not good)
