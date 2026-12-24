"""Does the brush need a world model? The decision after the first real session, fixed before the data.

RULE: go on with the JEPA only if the best formula's error on brush strokes it was not fitted to is at
least RATIO times the difference between identical strokes. Otherwise the formula is enough.

Error of a predicted stroke = area where it disagrees with the real mark / length of the stroke, in mm:
0.3 means the mark is on average 0.3 mm too wide, too narrow or beside its place.

    python gate.py --selftest          # two practice brushes with a known right answer
    python gate.py --session arm/out/<run>/session.npz
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
from torch import nn

import brush
import sim
from renderer_model import blur, photo_to_ink

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
WIN, SIZE = 84, 224                      # pixels of the window cut out around each stroke, and of the page
GRAIN, REACH = 0.15, 8.0                 # ink below this is camera grain; mm around the stroke that count
RATIO = 1.25   # set on practice brushes, seeds 0-1 (0.9-1.0 against 1.5-1.6), before any real stroke
PX = sim.PAGE_MM / SIZE                  # mm per pixel
MM = sim.MM


def cut(pages, corner):
    return torch.stack([p[y:y + WIN, x:x + WIN] for p, (x, y) in zip(pages, corner.tolist())])


class Data:
    def __init__(self, cmd, before, after, label, sheet):
        self.cmd, self.label = cmd.float(), list(label)
        new = (photo_to_ink(after.float()) - photo_to_ink(before.float())).clamp(0, 1)
        mid = self.cmd[..., :2].mean(1) * SIZE
        self.corner = (mid - WIN / 2).round().long().clamp(0, SIZE - WIN)
        ink = ((cut(new, self.corner) - GRAIN) / (1 - GRAIN)).clamp(0, 1)
        p, _ = brush.curve(self.cmd)
        g = torch.stack(torch.meshgrid(torch.arange(WIN), torch.arange(WIN), indexing="xy"), -1).view(1, -1, 2) + .5
        far = torch.cdist((g + self.corner[:, None]) / SIZE, p[..., :2]).amin(2).view(-1, WIN, WIN)
        self.near = (far < REACH * MM).float()          # other strokes and bare paper do not count
        self.ink = (ink * self.near).to(DEV)
        self.near = self.near.to(DEV)
        self.length = (p[:, 1:, :2] - p[:, :-1, :2]).norm(dim=-1).sum(1) / MM
        self.hist = self.history(torch.as_tensor(sheet))

    def history(self, sheet):
        """What a model with memory may know: the strokes before this one on the same sheet."""
        h, run = [], torch.zeros(4)
        for i in range(len(self.cmd)):
            if i == 0 or sheet[i] != sheet[i - 1]:
                run = torch.zeros(4)
            h.append(run.clone())
            pr, L = self.cmd[i, :, 2].mean(), self.length[i] / 30
            run = torch.stack([run[0] * .7 + pr * L, pr, run[2] + pr * L / 4, L])
        return torch.stack(h)


class Formula(nn.Module):
    """A deliberately strong formula: 12 numbers for the arm, 2 for gear play, 7 for the brush (width at
    two pressures and a power, trailing behind the motion, width by direction, fading along the sheet)."""

    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.zeros(12))
        self.play = nn.Parameter(torch.zeros(2))
        self.b = nn.Parameter(torch.zeros(8))

    def mark(self, cmd, hist):
        p, d = brush.curve(cmd)
        xy, pr = p[..., :2], p[..., 2].clamp_min(1e-3)
        c = 2 * xy - 1
        basis = torch.stack([torch.ones_like(c[..., 0]), c[..., 0], c[..., 1], c[..., 0] ** 2, c[..., 0] * c[..., 1], c[..., 1] ** 2], -1)
        xy = xy + MM * torch.einsum("bnk,kd->bnd", basis, self.a.view(6, 2)) + MM * self.play * d
        b = self.b
        xy = xy - MM * d * (1 + b[3])[None, None] * 1.5 * pr[..., None]
        w = 0.8 * torch.exp(b[0]) + 2.5 * torch.exp(b[1]) * pr ** torch.exp(0.3 * b[2] + 0.2)
        w = w * (1 + 0.2 * b[4] * d[..., 0] ** 2 + 0.2 * b[5] * d[..., 0] * d[..., 1])
        ink = torch.sigmoid(3 + b[6] - torch.relu(b[7]) * hist[:, 2:3]).expand_as(w)
        return xy, w.clamp_min(.2) * MM, ink

    def forward(self, cmd, hist, corner):
        xy, w, ink = self.mark(cmd, hist)
        k = SIZE / WIN
        return sim.render(xy * k - corner[:, None] / WIN, w * k, ink, WIN, chunk=5)

    def prior(self):
        return 2e-4 * sum((q ** 2).sum() for q in self.parameters())


class SmallNet(Formula):
    """The rival in FRIDA's spirit: the formula plus a small network that corrects width, place and ink
    along the stroke. memory=True also shows it the strokes before."""

    def __init__(self, memory):
        super().__init__()
        self.memory = memory
        self.net = nn.Sequential(nn.Linear(9 + 4 * memory, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 4))
        nn.init.zeros_(self.net[4].weight); nn.init.zeros_(self.net[4].bias)

    def mark(self, cmd, hist):
        xy, w, ink = super().mark(cmd, hist)
        p, d = brush.curve(cmd)
        n = p.shape[1]
        t = torch.linspace(-1, 1, n, device=cmd.device)[None, :, None].expand(len(cmd), n, 1)
        back = torch.cat([d[:, :1].expand(-1, 4, -1), d[:, :-4]], 1)           # where it was heading just before
        f = [p[..., 2:], d, back, d * p[..., 2:], t, t ** 2]
        if self.memory:
            f.append(hist[:, None].expand(-1, n, -1))
        o = self.net(torch.cat(f, -1))
        return xy + MM * o[..., :2], w * torch.exp(0.5 * o[..., 2]), (ink * torch.exp(-torch.relu(o[..., 3]))).clamp(0, 1)

    def prior(self):
        return super().prior() + 3e-4 * sum((q ** 2).sum() for q in self.net.parameters())


def error(pred, real, length):
    """mm, see the top of the file."""
    return ((pred - real).abs().sum((1, 2)).cpu() * PX * PX / length)


def fit(model, D, idx, steps):
    model = model.to(DEV)
    cmd, hist, cor, ink, near = D.cmd[idx].to(DEV), D.hist[idx].to(DEV), D.corner[idx].to(DEV), D.ink[idx], D.near[idx]
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = 0.04 * 0.5 * (1 + math.cos(math.pi * s / steps)) + 1e-3
        sig = (3.0, 1.5, 0.7)[min(2, 3 * s // steps)]
        loss = (blur(model(cmd, hist, cor) * near, sig) - blur(ink, sig)).square().mean() * 100 + model.prior()
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def aligned(pred, real, length, reach=4):
    """error() after the best shift of up to `reach` pixels: where the arm puts the stroke is the
    calibration's business, here only the mark itself counts."""
    pred, real = pred.cpu(), real.cpu()
    e = torch.stack([error(torch.roll(pred, (dy, dx), (1, 2)), real, length)
                     for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)])
    return e.amin(0)


def decide(D, folds=4, steps=150, seed=0, which=("formula", "small network", "small network + memory")):
    """Each stroke was drawn twice (labels like B7.1 and B7.2). Whole strokes are held out, both copies."""
    t0 = time.time()
    name = [l.split(".")[0] for l in D.label]
    ids = sorted(set(name))
    one, two = (torch.tensor([D.label.index(f"{n}.{c}") for n in ids]) for c in (1, 2))
    pair = aligned(D.ink[one], D.ink[two], D.length[one], reach=6)
    B = torch.tensor([n[0] == "B" for n in ids])
    fold = {n: k % folds for k, n in enumerate(np.random.default_rng(seed).permutation(ids).tolist())}
    models = {"formula": Formula, "small network": lambda: SmallNet(False), "small network + memory": lambda: SmallNet(True)}
    out, res = {}, dict(chance_mm=pair[B].median().item(), chance_plus_memory_mm=pair[~B].median().item())
    for key in which:
        e, raw = torch.zeros(len(name)), torch.zeros(len(name))
        for f in range(folds):
            test = np.array([i for i, n in enumerate(name) if fold[n] == f]); train = np.array([i for i, n in enumerate(name) if fold[n] != f])
            torch.manual_seed(seed)
            m = fit(models[key](), D, train, steps)
            with torch.no_grad():
                pred = m(D.cmd[test].to(DEV), D.hist[test].to(DEV), D.corner[test].to(DEV)) * D.near[test]
            e[test], raw[test] = aligned(pred, D.ink[test], D.length[test]), error(pred, D.ink[test], D.length[test])
        # judged on the B strokes, the ones whose chance level is known
        k = torch.cat([one[B], two[B]])
        out[key] = e[k].median().item()
        res[key + "_mm"], res[key + "_with_position_mm"] = out[key], raw.median().item()
    if "formula" in out:
        res["formula_over_chance"] = out["formula"] / res["chance_mm"]
        res["go"] = bool(res["formula_over_chance"] >= RATIO)
    res["seconds"] = round(time.time() - t0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", nargs="?", const="both", choices=["both", "formula", "memory"])
    ap.add_argument("--session")
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    ap.add_argument("--formula-only", action="store_true")
    a = ap.parse_args()
    which = ("formula",) if a.formula_only else ("formula", "small network", "small network + memory")
    if a.selftest:
        for memory in {"both": (False, True), "formula": (False,), "memory": (True,)}[a.selftest]:
            for seed in a.seed:
                gen = torch.Generator().manual_seed(seed)
                cmd, label, sheet = brush.session(gen)
                b, f = brush.practice_brush(cmd, sheet, sim.sample_arms(1, gen=gen), memory, gen)
                if seed == 0:
                    import cv2
                    cv2.imwrite(f"docs/img/03_practice_brush_{'memory' if memory else 'formula'}.png", (torch.cat(list(f[11::12]), 1).numpy() * 255).astype("uint8"))
                r = decide(Data(cmd, b, f, label, sheet), seed=seed, which=which)
                print("memory brush (GO is right)" if memory else "formula brush (NO is right)", "seed", seed,
                      {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    else:
        z = np.load(a.session, allow_pickle=False)
        print(json.dumps(decide(Data(*(torch.as_tensor(z[k]) for k in ("cmd", "before", "after")), z["label"], z["sheet"]), which=which), indent=1))


if __name__ == "__main__":
    main()
