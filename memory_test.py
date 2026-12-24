"""Does the brush remember? The first real brush session answers this, without fitting any model.

DESIGN. 12 different test strokes S. Each is painted four times: twice after a light stroke (L) and twice
after a heavy one (H). A block is  L S H S  or  H S L S, on one row of a sheet. The second block of the
same S is on another sheet, in the opposite order. 24 blocks, 96 strokes, 8 sheets.

STATISTIC. D = mark of S after H minus mark of S after L, inside one block. Whatever the arm does wrong with
S it does all four times, so it is not in D. What is left in D is memory plus chance. Chance differs between
the two blocks of an S, memory does not:  share = sum <D1, D2> / sum (|D1|^2 + |D2|^2) / 2.
Order in the block and place in the row are swapped between the two blocks, so a steady fading of the ink or
a tilted page pulls the share down, never up.

RULE, fixed before any real stroke: the brush remembers if share > 0 with p < 0.05 (flipping the sign of D1
for each S, all 4096 ways). Its size in mm says whether anybody would see it.

    python memory_test.py --practice 20         # made-up brushes: how often is it right?
    python memory_test.py --session session.npz
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import torch

import brush
import sim
from renderer_model import blur, photo_to_ink

MM, SIZE, WIN, REACH, GRAIN = sim.MM, 224, 64, 9.0, 0.15
PX = sim.PAGE_MM / SIZE
DEEP = 3.0                                   # mm of press at pressure 1, for the taper


def design(gen, n_s=12):
    """cmd (96, 4, 3), labels like 'S7H.1' (test stroke 7, after a heavy one, block 1) or 'H7.1', sheets."""
    r = lambda *s: torch.rand(*s, generator=gen)

    def stroke(L, pr, bend=1.6):
        a, b1, b2 = 6.2832 * r(1).item(), bend * (r(1).item() - .5), bend * (r(1).item() - .5)
        u = torch.tensor([a, a + b1, a + b1 + b2])
        xy = torch.cat([torch.zeros(1, 2), (torch.stack([u.cos(), u.sin()], 1) * L * MM / 3).cumsum(0)])
        return torch.cat([xy - (xy.amin(0) + xy.amax(0)) / 2, pr[:, None]], 1)

    blocks = []
    for i in range(n_s):
        S = stroke(14 + 8 * r(1).item(), .35 + .4 * r(4))
        for b, order in ((1, "LH"), (2, "HL")) if i % 2 else ((1, "HL"), (2, "LH")):
            row = []
            for k in order:                  # a fresh L or H every time: only light or heavy is what they share
                row += [(f"{k}{i}.{b}", stroke(8, torch.full((4,), .15)) if k == "L" else stroke(24, .85 + .15 * r(4))), (f"S{i}{k}.{b}", S)]
            blocks.append((b, row))
    first, second = [x for x in blocks if x[0] == 1], [x for x in blocks if x[0] == 2]
    order = [first[i] for i in torch.randperm(n_s, generator=gen)] + [second[i] for i in torch.randperm(n_s, generator=gen)]
    cmd, label, sheet = [], [], []
    for n, (_, row) in enumerate(order):
        for c, (name, s) in enumerate(row):
            s = s.clone()
            s[:, :2] = (s[:, :2] + torch.tensor([.14 + .24 * c, .18 + .32 * (n % 3)])).clamp(.02, .98)
            cmd.append(s); label.append(name); sheet.append(n // 3)
    return torch.stack(cmd), label, torch.tensor(sheet)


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
        key = l[1:].split(".")[0].rstrip("LH") if l[0] == "S" else l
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


def test(ink, label, length, smooth=0.7):
    ids = sorted({l[1:].split(".")[0].rstrip("LH") for l in label if l[0] == "S"}, key=int)
    at = {l: i for i, l in enumerate(label)}
    D1, D2, size, chance = [], [], [], []
    for i in ids:
        m = [ink[at[f"S{i}{k}.{b}"]] for b in (1, 2) for k in "HL"]                # H1 L1 H2 L2
        ref = torch.stack(m).mean(0)
        for _ in range(2):
            m = [onto(x, ref) for x in m]; ref = torch.stack(m).mean(0)
        h1, l1, h2, l2 = m
        D1.append(blur(h1 - l1, smooth)); D2.append(blur(h2 - l2, smooth))
        L = length[at[f"S{i}H.1"]].item()
        mm = lambda x: x.abs().sum().item() * PX * PX / L
        size.append(mm((h1 + h2 - l1 - l2) / 2)); chance.append((mm(h1 - h2) + mm(l1 - l2)) / 2)
    D1, D2 = torch.stack(D1).flatten(1), torch.stack(D2).flatten(1)
    dot, energy = (D1 * D2).sum(1).double().numpy(), ((D1 ** 2).sum(1) + (D2 ** 2).sum(1)).double().numpy() / 2
    signs = np.array(list(itertools.product((1, -1), repeat=len(ids))))
    p = float((signs @ dot >= dot.sum() - 1e-12).mean())
    return dict(share=dot.sum() / energy.sum(), p=p, remembers=bool(p < 0.05 and dot.sum() > 0),
                heavy_minus_light_mm=float(np.median(size)), same_stroke_again_mm=float(np.median(chance)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--practice", type=int, help="this many made-up sessions per kind of brush")
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--kinds", nargs="+", default=["none", "memory"])
    ap.add_argument("--session")
    a = ap.parse_args()
    torch.set_num_threads(2)
    length = lambda c: (lambda p: (p[:, 1:, :2] - p[:, :-1, :2]).norm(dim=-1).sum(1) / MM)(brush.curve(c)[0])
    if a.session:
        z = np.load(a.session, allow_pickle=False); cmd = torch.tensor(z["cmd"]).float()
        print(json.dumps(test(marks(cmd, torch.tensor(z["before"]), torch.tensor(z["after"])), [str(l) for l in z["label"]], length(cmd)), indent=1))
        return
    for kind in a.kinds:
        rs = []
        for seed in range(a.first_seed, a.first_seed + a.practice):
            gen = torch.Generator().manual_seed(seed)
            cmd, label, sheet = design(gen)
            b, f = brush.practice_brush(as_painted(cmd, label, gen), sheet, sim.sample_arms(1, gen=gen), kind == "memory", gen)
            rs.append(test(marks(cmd, b, f), label, length(cmd)))
        col = lambda k: np.array([r[k] for r in rs])
        print(f"{kind:7s} brush, {len(rs)} sessions: 'remembers' {col('remembers').sum()} times; share median {np.median(col('share')):.2f} "
              f"({col('share').min():.2f} to {col('share').max():.2f}); heavy minus light {np.median(col('heavy_minus_light_mm')):.2f} mm, "
              f"same stroke again {np.median(col('same_stroke_again_mm')):.2f} mm; p {np.round(np.sort(col('p')), 3).tolist()}", flush=True)


if __name__ == "__main__":
    main()
