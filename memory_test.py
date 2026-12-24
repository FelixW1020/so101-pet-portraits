"""Does the brush remember? The first real brush session answers this, without fitting any model.

DESIGN. A few test strokes S (--shapes, 2), each painted many times: half of them after the same light stroke L,
half after the same heavy one H. A block is  L S H S  or  H S L S, on one row of a sheet. Blocks come in pairs:
the two orders, on the same row of two sheets. So each S is painted after L and after H on the same two spots.

STATISTIC. E = marks of S after H minus marks of S after L, summed over a pair. What the arm does wrong with S,
on these spots, is in both and drops out; so does a slow fading of the ink. What is left is memory, the same in
every pair, plus chance, which is not:  T = sum over two different pairs of the same S of <Ei, Ej>.

RULE, fixed on 23 Dec 2026 before any real stroke: the brush remembers if T > 0 with p < 0.05 (sign of each E
flipped at random, 4000 draws). It is worth a world model if, besides, heavy_minus_light is at least WORTH mm of
line width. Two strokes that differ only by chance give 0.08-0.10.
  remembers and worth it          go on with the JEPA
  not, and below WORTH            no: a formula or a small network without memory is enough
  p >= 0.05 but at least WORTH    unclear: paint the 96 strokes once more, test all 192 together against p < 0.025

CHECKED on made-up brushes with seeds never used before, 96 strokes: without memory 0 of 20 "remember", with it
18 of 20, with half as much splay 11 of 12. Painted by the pretend arm, with its height errors: without memory 0 of
24, with it 19 of 24 (the other 5 "unclear"). Half a session (48 strokes) can never reach p < 0.05: too few pairs.
How much a real brush remembers is not known; the made-up amount is a guess.

*Failed before (23 Dec):* 12 different S, 2 blocks each. It noticed 1 of 20 made-up brushes with memory.

    python memory_test.py --practice 20         # made-up brushes: how often is it right?
    python memory_test.py --session session.npz [second_session.npz]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

import brush
import sim
from renderer_model import blur, photo_to_ink

MM, SIZE, WIN, REACH, GRAIN = sim.MM, 224, 64, 9.0, 0.15
PX = sim.PAGE_MM / SIZE
EDGE, CLEAR, WORTH = 6.0, 8.0, 0.15          # mm: to the page's edge, between the middles of two strokes; see RULE
DEEP = 3.0                                   # mm of press at pressure 1, for the taper


def parts(label):
    """'S1H.7' -> ('S', 1, 'H', 7); 'L0.3' -> ('L', 0, '', 3)"""
    name, block = label.split(".")
    return name[0], int(name[1:].rstrip("LH")), name[-1] if name[0] == "S" else "", int(block)


def design(gen, n_s=2, n_b=12):
    """cmd (4 n_s n_b, 4, 3), labels like 'S1H.7' (test stroke 1, after a heavy one, block 7) or 'H1.7' (the heavy
    one before it), sheets. Blocks 2b and 2b + 1 are a pair: the same row of two sheets that follow each other."""
    r = lambda *s: torch.rand(*s, generator=gen)

    def stroke(L, pr, bend=1.6):
        a, b1, b2 = 6.2832 * r(1).item(), bend * (r(1).item() - .5), bend * (r(1).item() - .5)
        u = torch.tensor([a, a + b1, a + b1 + b2])
        xy = torch.cat([torch.zeros(1, 2), (torch.stack([u.cos(), u.sin()], 1) * L * MM / 3).cumsum(0)])
        p, _ = brush.curve(torch.cat([xy, xy[:, :1]], 1)[None], 60)
        return torch.cat([xy - (p[0, :, :2].amin(0) + p[0, :, :2].amax(0)) / 2, pr[:, None]], 1)
    e = EDGE * MM
    col, row = e + (1 - 2 * e) * (torch.arange(4) + .5) / 4, e + (1 - 2 * e) * (torch.arange(3) + .5) / 3
    todo = [(i, b) for b in range(n_b // 2) for i in torch.randperm(n_s, generator=gen).tolist()]      # one row each
    while True:
        S = [stroke(14 + 5 * r(1).item(), .35 + .4 * r(4)) for _ in range(n_s)]
        L, H = stroke(8, torch.full((4,), .15)), stroke(22, .85 + .15 * r(4))
        cmd, label, sheet = [], [], []
        for k in range(0, len(todo), 3):
            for twin in (0, 1):
                for n, (i, b) in enumerate(todo[k:k + 3]):
                    c = 0
                    for o in ("LH", "HL")[(b + i + twin) % 2]:
                        for name, s in ((f"{o}{i}.{2 * b + twin}", L if o == "L" else H), (f"S{i}{o}.{2 * b + twin}", S[i])):
                            s = s.clone(); s[:, 0] += col[c]; s[:, 1] += row[n]; c += 1
                            cmd.append(s); label.append(name); sheet.append(2 * (k // 3) + twin)
        cmd, sheet = torch.stack(cmd), torch.tensor(sheet)
        p, _ = brush.curve(cmd, 40)
        d = torch.cdist(p[:12, :, :2].reshape(-1, 2), p[:12, :, :2].reshape(-1, 2)).view(12, 40, 12, 40).amin((1, 3))
        far = [torch.cdist(p[i, :, :2], p[j, :, :2]).min() for i in range(len(p)) for j in range(max(0, i - 11), i) if sheet[i] == sheet[j]] if d[~torch.eye(12, dtype=bool)].min() >= CLEAR * MM else [torch.tensor(0.)]
        if p[..., :2].min() >= e and p[..., :2].max() <= 1 - e and min(far) >= CLEAR * MM:
            return cmd, label, sheet


def as_painted(cmd, label, gen, same=0.25, cell=0.15):
    """The command as an arm carries it out: pressure tapered at both ends, a height error that every copy of
    a stroke shares (`same`, mm) and one that changes with the place on the page (`cell`, mm)."""
    p, _ = brush.curve(cmd)
    p = p.clone()
    s = torch.cat([torch.zeros(len(p), 1), (p[:, 1:, :2] - p[:, :-1, :2]).norm(dim=-1).cumsum(1)], 1) / MM
    n = lambda *k: torch.randn(*k, generator=gen)
    t = torch.linspace(-1, 1, p.shape[1])
    shared = {}
    for i, l in enumerate(label):
        key = parts(l)[:2]
        a = shared.setdefault(key, (same * n(3) / DEEP).tolist())
        e = a[0] + a[1] * t + a[2] * torch.cos(6.2832 * t) + cell * n(1).item() / DEEP
        p[i, :, 2] = torch.minimum((p[i, :, 2] + e).clamp_min(0), torch.minimum(s[i] * .5, (s[i, -1] - s[i]) * 1.0) / DEEP)
        p[i, :, :2] += 0.3 * MM * n(1, 2)
    return p


def marks(cmd, before, after):
    """The ink each stroke added, in a window centred on the command (sub-pixel)."""
    new = (photo_to_ink(after.float()) - photo_to_ink(before.float())).clamp(0, 1)
    p, _ = brush.curve(cmd.float())
    mid = p[..., :2].mean(1)
    g = (torch.arange(WIN) + .5 - WIN / 2) / SIZE
    grid = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1)[None] + mid[:, None, None]
    out = torch.nn.functional.grid_sample(new[:, None], grid * 2 - 1, align_corners=False)[:, 0]
    far = torch.cdist(grid.view(len(p), -1, 2), p[..., :2]).amin(2).view(-1, WIN, WIN)
    return ((out - GRAIN) / (1 - GRAIN)).clamp(0, 1) * (far < REACH * MM)


def onto(a, ref, reach=2.0, step=0.5):
    """`a` moved by up to `reach` pixels so that it lies best on `ref`: small place errors are the arm's."""
    ax = np.arange(-reach, reach + .01, step)
    th = torch.tensor([[[1, 0, 2 * dx / WIN], [0, 1, 2 * dy / WIN]] for dy in ax for dx in ax], dtype=torch.float32)
    m = torch.nn.functional.grid_sample(a[None, None].expand(len(th), 1, WIN, WIN),
                                        torch.nn.functional.affine_grid(th, (len(th), 1, WIN, WIN), align_corners=False), align_corners=False)[:, 0]
    return m[(m - ref).square().sum((1, 2)).argmin()]


def test(ink, label, length, smooth=0.7, draws=4000, level=0.05):
    at = {l: i for i, l in enumerate(label)}
    ids = sorted({parts(l)[1] for l in label})
    G, size, chance = [], [], []
    for i in ids:
        whole = {b for b in {parts(l)[3] for l in label} if f"S{i}H.{b}" in at and f"S{i}L.{b}" in at}
        blocks = sorted(b for b in whole if b ^ 1 in whole)                    # only pairs with both twins
        m = [ink[at[f"S{i}{k}.{b}"]] for b in blocks for k in "HL"]
        ref = torch.stack(m).mean(0)
        for _ in range(2):
            m = [onto(x, ref) for x in m]; ref = torch.stack(m).mean(0)
        h, l = torch.stack(m[0::2]), torch.stack(m[1::2])
        d = (h - l)[0::2] / 2 + (h - l)[1::2] / 2                      # blocks 2b and 2b + 1 are twins
        D = torch.stack([blur(x, smooth) for x in d]).flatten(1).double().numpy()
        G.append(D @ D.T)
        mm = lambda x: x.abs().sum().item() * PX * PX / length[at[f"S{i}H.{blocks[0]}"]].item()
        size.append(mm((h - l).mean(0))); chance.append(np.median([mm(x - y) for g in (h, l) for x, y in zip(g[0::2], g[1::2])]))
    rng = np.random.default_rng(0)
    T = lambda sg: sum(((s @ g) * s).sum(-1) - np.trace(g) for s, g in zip(sg, G))
    one = T([np.ones((1, len(g))) for g in G])[0]
    many = T([rng.choice([-1.0, 1.0], (draws, len(g))) for g in G])
    p = float(((many >= one - 1e-9).sum() + 1) / (draws + 1))
    share = one / sum(np.trace(g) * (len(g) - 1) for g in G)          # 1 = every D the same, 0 = only chance
    size, remembers = float(np.median(size)), bool(p < level and one > 0)
    verdict = "go on with the JEPA" if remembers and size >= WORTH else ("no: it remembers, but too little to see" if remembers else "no: a brush without memory explains it") if size < WORTH else "unclear: paint the 96 strokes once more"
    if min(len(g) for g in G) < 6:
        verdict = "none yet: sheets are missing, draw those first"
    return dict(share=float(share), p=p, remembers=remembers, worth_a_world_model=bool(remembers and size >= WORTH), verdict=verdict, pairs=[len(g) for g in G], heavy_minus_light_mm=size, same_stroke_again_mm=float(np.median(chance)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--practice", type=int, help="this many made-up sessions per kind of brush")
    ap.add_argument("--shapes", type=int, default=2); ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--kinds", nargs="+", default=["none", "memory"])
    ap.add_argument("--strength", type=float, default=1.0, help="of the made-up memory")
    ap.add_argument("--paths", help="a session.npz of the pretend arm: paint along its `measured` paths")
    ap.add_argument("--frames", type=int, default=8); ap.add_argument("--same", type=float, default=0.25); ap.add_argument("--cell", type=float, default=0.15)
    ap.add_argument("--session", nargs="+")
    a = ap.parse_args()
    torch.set_num_threads(2)
    length = lambda c: (lambda p: (p[:, 1:, :2] - p[:, :-1, :2]).norm(dim=-1).sum(1) / MM)(brush.curve(c)[0])
    if a.session:
        ink, label, cmds = [], [], []
        for k, f in enumerate(a.session):                    # blocks of a second session count on from 100
            z = np.load(f, allow_pickle=False); cmds.append(torch.tensor(z["cmd"]).float())
            ink.append(marks(cmds[-1], torch.tensor(z["before"]), torch.tensor(z["after"])))
            label += ["{}.{}".format(l.split(".")[0], int(l.split(".")[1]) + 100 * k) for l in map(str, z["label"])]
        print(json.dumps(test(torch.cat(ink), label, length(torch.cat(cmds)), level=0.05 if len(a.session) == 1 else 0.025), indent=1))
        return
    for kind in a.kinds:
        rs = []
        for seed in range(a.first_seed, a.first_seed + a.practice):
            gen = torch.Generator().manual_seed(seed)
            if a.paths:
                z = np.load(a.paths, allow_pickle=False)
                cmd, label, sheet, path = torch.tensor(z["cmd"]).float(), [str(l) for l in z["label"]], torch.tensor(z["sheet"]), torch.tensor(z["measured"]).float()
            else:
                cmd, label, sheet = design(gen, a.shapes, a.blocks); path = cmd
            b, f = brush.practice_brush(as_painted(path, label, gen, a.same, a.cell), sheet, sim.sample_arms(1, gen=gen), kind == "memory", gen, strength=a.strength, frames=a.frames)
            rs.append(test(marks(cmd, b, f), label, length(cmd)))
        col = lambda k: np.array([r[k] for r in rs])
        print(f"{a.shapes} shapes x {a.blocks} blocks, strength {a.strength:g}, cell {a.cell:g} mm: {kind:7s} brush, {len(rs)} sessions: 'remembers' {col('remembers').sum()} times, worth a world model {col('worth_a_world_model').sum()} times; share median {np.median(col('share')):.2f} "
              f"({col('share').min():.2f} to {col('share').max():.2f}); heavy minus light {np.median(col('heavy_minus_light_mm')):.2f} mm, "
              f"same stroke again {np.median(col('same_stroke_again_mm')):.2f} mm; p {np.round(np.sort(col('p')), 3).tolist()}", flush=True)


if __name__ == "__main__":
    main()
