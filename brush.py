"""Brush strokes: the stroke format with pressure, and two PRACTICE brushes.

A brush stroke is (4, 3): a cubic Bezier in x, y (page fractions) and pressure (0 = tip just touching,
1 = deepest allowed press). The practice brushes exist to test code, above all gate.py. They are built
from formulas, so nothing measured on them says anything about a real brush (see NOTEBOOK.md: that
mistake was made once, with the marker).
"""
from __future__ import annotations

import math

import torch

import sim

MM = sim.MM


def curve(ctrl, n=20):
    """(B, 4, D) control points, or a path of more points (B, n, D) as the arm measured it
    -> (B, n, D) points, and unit direction of travel (B, n, 2)."""
    if ctrl.shape[1] > 4:
        m = ctrl.shape[1]
        i = torch.arange(m, device=ctrl.device)            # over 4 points: joint readings are rounded
        d = ctrl[:, (i + 2).clamp(max=m - 1), :2] - ctrl[:, (i - 2).clamp(min=0), :2]
        return ctrl, d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    t = torch.linspace(0, 1, n, device=ctrl.device)[:, None]
    b = torch.cat([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3], 1)
    p = torch.einsum("nk,bkd->bnd", b, ctrl)
    d = torch.cat([p[:, 1:, :2] - p[:, :-1, :2], p[:, -1:, :2] - p[:, -2:-1, :2]], 1)
    return p, d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def session(gen, blocks=12):
    """4 strokes per block, 48 as standard, like the first real session: blocks drawn in the order A B A B, so every stroke is
    drawn twice. Both B's follow the same A: their difference is chance. The two A's follow different
    strokes: anything beyond chance is memory. 3 blocks to a sheet, one stroke per cell of a 3 x 4 grid."""
    r = lambda *s: torch.rand(*s, generator=gen)

    def stroke(kind):
        L = {"heavy": 26, "long": 30}.get(kind, 10 + 20 * r(1).item()) * MM
        a, b1, b2 = 6.2832 * r(1).item(), 2.2 * (r(1).item() - .5), 2.2 * (r(1).item() - .5)
        u = torch.tensor([a, a + b1, a + b1 + b2])
        xy = torch.cat([torch.zeros(1, 2), (torch.stack([u.cos(), u.sin()], 1) * L / 3).cumsum(0)])
        pr = {"heavy": .85 + .15 * r(4), "long": .5 + .3 * r(4)}.get(kind, r(4))
        return torch.cat([xy - (xy.amin(0) + xy.amax(0)) / 2, pr[:, None]], 1)

    cmd, label = [], []
    for block in range(blocks):
        A, B = stroke(("heavy", "varied", "long")[block % 3]), stroke("varied")
        for copy in (1, 2):
            for name, c in (("A", A), ("B", B)):
                i = len(cmd) % 12
                cell = torch.tensor([(i % 3 + .5) / 3, (i // 3 + .5) / 4]) * .86 + .07
                c = c.clone()
                c[:, :2] = (c[:, :2] + cell).clamp(.03, .97)
                cmd.append(c); label.append(f"{name}{block}.{copy}")
    return torch.stack(cmd), label, torch.arange(len(cmd)) // 12


@torch.no_grad()
def practice_brush(cmd, sheet, z, memory, gen, size=224, noise=1.0, strength=1.0, frames=1):
    """Photos before and after each stroke. memory=False: width and trailing follow a short formula.
    memory=True: bristles stay bent and splayed, ink runs down, and both carry over between strokes.
    frames: camera pictures averaged per photo (only the grain gets less, not the light or the flattening).
    strength: times the splay, which is a guess of mine and not measured on any brush."""
    rn = lambda *s: torch.randn(*s, generator=gen)
    pts, _ = curve(cmd)
    a = sim.unpack(z.expand(len(cmd), -1))
    path = sim.smooth_error(pts[..., :2], a)
    before, after, page = [], [], torch.zeros(1, size, size)
    bend, splay, wet = torch.zeros(2), 0.0, 1.0
    for i in range(len(cmd)):
        if i == 0 or sheet[i] != sheet[i - 1]:
            page, wet, splay, bend = torch.zeros(1, size, size), 1.0, 0.0, torch.zeros(2)
        p = (pts[i, :, 2] + noise * 0.04 * rn(1)).clamp_min(0)
        out, wid, ink = [], [], []
        for j in range(pts.shape[1]):
            step = (path[i, j] - path[i, max(j - 1, 0)]).norm().item() / MM
            d = (path[i, j] - path[i, j - 1]) if j else (path[i, 1] - path[i, 0])
            d = d / d.norm().clamp_min(1e-9)
            goal = -d * 2.0 * MM * p[j]
            if memory:
                bend = bend + (goal - bend) * (1 - math.exp(-step / 6))          # bristles turn slowly
                splay += (max(p[j].item() - .4, 0) * 1.6 * strength - splay) * (1 - math.exp(-step / 25))
                wet *= math.exp(-step * (0.3 + p[j].item()) / 160)
                w = 0.6 + 3.0 * p[j].item() ** 1.4 * (0.55 + 0.45 * wet) * (1 + 0.8 * splay)
            else:
                bend, w = goal, 0.6 + 3.0 * p[j].item() ** 1.4
            out.append(path[i, j] + bend); wid.append(w * MM); ink.append(0.35 + 0.65 * wet if memory else 1.0)
        q = torch.stack(out) + noise * 0.15 * MM * rn(1, 2)
        before.append(sim.photo(page, gen, 0.015 / frames ** .5)[0])
        page = torch.maximum(page, sim.render(q[None], torch.tensor([wid]), torch.tensor([ink]), size, chunk=5))
        after.append(sim.photo(page, gen, 0.015 / frames ** .5)[0])
        wet, splay, bend = min(1.0, wet + .12), splay * .85, bend * .85              # rest while the photo is taken
    return torch.stack(before), torch.stack(after)
