"""Does the arm draw better because its world model learned from its own strokes?

A pretend real arm (held-out z, plus an error that is in no training arm) draws portraits of 32 strokes
in a row under several conditions, with the same targets and the same noise in all of them.

    python learn_sim.py --out runs/learn/renderer --conditions open renderer oracle
    python learn_sim.py --out runs/learn/jepa --ckpt runs/full/wm.pt --conditions open frozen renderer strong jepa jepa_ft oracle \
        --targets data/controlsketch/prep_catdog/strokes.npy --start 300 --every 1
    python learn_sim.py --plot runs/learn/jepa

conditions: open (commands = targets), frozen (JEPA, z = 0, never updated), renderer (plain calibration,
refitted after each portrait), jepa (z fitted after each portrait), jepa_ft (z, then the predictor's
weights), oracle (true z and true extra error). Extra controls: strong, play (calibration + two backlash
numbers), simfit, oracle_z (true z only), jepa_true (the JEPA told the true z: the best a z-fit can give).
ARM_PLAY=wide gives the test arms the larger gear play measured in docs/notes_arm.md; see sim.py.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

import sim
from planner import JEPAModel, draw_portrait
from renderer_model import FittedSimulator, OracleModel, PlayRenderer, RendererModel, StrongRenderer


# --- the pretend real arm ---------------------------------------------------------------------------
class Extra:
    """A position error outside sim.SPEC, different for each arm. `amp` is its size in mm (rms).

    ripple: two waves across the page, 18-35 mm long, like an eccentric gear.
    click:  the pen jumps sideways when it crosses a line, like a loose joint.
    """

    def __init__(self, kind, amp, n, gen):
        r = lambda *s: torch.rand(*s, generator=gen)
        a, b = 2 * math.pi * r(n, 2), 2 * math.pi * r(n, 2)
        self.kind, self.amp = kind, amp
        self.par = [torch.stack([a.cos(), a.sin()], -1), torch.stack([b.cos(), b.sin()], -1),
                    2 * math.pi * r(n, 2), (18 + 17 * r(n, 2)) * sim.MM, 0.3 * (r(n, 2) - 0.5)]

    def to(self, dev):
        e = Extra.__new__(Extra)
        e.kind, e.amp, e.par = self.kind, self.amp, [p.to(dev) for p in self.par]
        return e

    def rows(self, arm):
        across, push, phase, wave, off = (p[arm] for p in self.par)  # each B, 2[, 2]

        def f(pts):
            s = torch.einsum("bnd,bkd->bnk", pts - 0.5, across)
            if self.kind == "ripple":
                h = torch.sin(2 * math.pi * s / wave[:, None] + phase[:, None])
            else:
                h = torch.tanh((s[..., :1] - off[:, None, :1]) / (1.0 * sim.MM)) * torch.tensor([1.0, 0.0], device=pts.device)
            return self.amp * sim.MM * torch.einsum("bnk,bkd->bnd", h, push)
        return f


class SimArm:
    """Takes commands, gives photos. `_true` is for the metric only."""

    def __init__(self, z, extra, seed, size=112):
        self._z, self._extra, self.seed, self.size = z, extra, seed, size
        self.portrait, self._true = -1, []

    def _photo(self):
        return sim.photo(self._ink, self._gen)

    def new_page(self):
        self.portrait += 1
        self.stroke, self._true = 0, []
        self._gen = torch.Generator().manual_seed(self.seed * 1000003 + self.portrait * 1009)
        self._ink = torch.zeros(len(self._z), self.size, self.size)
        return self._photo()

    def draw(self, ctrl):
        self.stroke += 1
        self._gen = torch.Generator().manual_seed(self.seed * 1000003 + self.portrait * 1009 + self.stroke)
        ex = None if self._extra is None else self._extra.rows(torch.arange(len(self._z)))
        t = sim.distort(ctrl, self._z, extra=ex, gen=self._gen)
        self._ink = torch.maximum(self._ink, sim.render(*t, size=self.size))
        self._true.append(t)
        return self._photo()


# --- the metric -------------------------------------------------------------------------------------
def to_line(p, a, b, bad=None):
    """mm from points p (N, 2) to the nearest of the segments a-b (M, 2)."""
    d = b - a
    t = ((p[:, None] - a) * d).sum(-1) / (d ** 2).sum(-1).clamp_min(1e-12)
    r = (p[:, None] - a - t.clamp(0, 1)[..., None] * d).norm(dim=-1) * sim.PAGE_MM
    return (r if bad is None else r.masked_fill(bad, 1e3)).amin(1).clamp_max(20.0)


def line(pts, k=3):
    """k points along each segment of (T, n, 2), and the length each one stands for."""
    f = ((torch.arange(k) + 0.5) / k)[:, None]
    a, b = pts[:, :-1, None], pts[:, 1:, None]
    return (a + f * (b - a)), (b - a).norm(dim=-1).expand(-1, -1, k)


def drawing_error(true, strokes):
    """Drawn ink against the target drawing in mm, the mean of both directions. Uses the true pen path.
    Returns whole-page distance and the same with each stroke held against its own target."""
    pts, _, ink = (torch.stack(x, 1) for x in zip(*true))  # A, T, 40, (2)
    page, own = [], []
    for p, i, s in zip(pts, ink, strokes):
        g = sim.bezier(s, 40)
        no = (i[:, 1:] + i[:, :-1]) / 2 < 0.5              # pen hardly marked the paper
        (dp, dw), (tp, tw) = line(p), line(g)
        dw = dw * ~no[..., None]
        a1, a2, b1, b2 = p[:, :-1], p[:, 1:], g[:, :-1], g[:, 1:]
        f = lambda x: x.flatten(0, 1) if x.dim() == 3 else x.flatten()
        d1 = to_line(dp.reshape(-1, 2), f(b1), f(b2))
        d2 = to_line(tp.reshape(-1, 2), f(a1), f(a2), f(no))
        page.append(((d1 * dw.reshape(-1)).sum() / dw.sum() + (d2 * tw.reshape(-1)).sum() / tw.sum()) / 2)
        o = []
        for t in range(len(p)):
            if no[t].all():
                o.append(20.0)
                continue
            d1, d2 = to_line(dp[t].reshape(-1, 2), b1[t], b2[t]), to_line(tp[t].reshape(-1, 2), a1[t], a2[t], no[t])
            o.append((((d1 * dw[t].reshape(-1)).sum() / dw[t].sum() + (d2 * tw[t].reshape(-1)).sum() / tw[t].sum()) / 2).item())
        own.append(sum(o) / len(o))
    return torch.stack(page).tolist(), own


# --- the targets ------------------------------------------------------------------------------------
def arc(cx, cy, rx, ry, a0, a1):
    """Part of an ellipse, angles in degrees, y down."""
    a0, a1 = math.radians(a0), math.radians(a1)
    k = 4 / 3 * math.tan((a1 - a0) / 4)
    P = lambda a: (cx + rx * math.cos(a), cy + ry * math.sin(a))
    D = lambda a: (-rx * math.sin(a), ry * math.cos(a))
    p, q, u, v = P(a0), P(a1), D(a0), D(a1)
    return [p, (p[0] + k * u[0], p[1] + k * u[1]), (q[0] - k * v[0], q[1] - k * v[1]), q]


def curve(x0, y0, x1, y1, bend=0.0):
    """A line that bows sideways by `bend` of its length."""
    dx, dy = x1 - x0, y1 - y0
    nx, ny = -dy * bend * 4 / 3, dx * bend * 4 / 3
    return [(x0, y0), (x0 + dx / 3 + nx, y0 + dy / 3 + ny), (x0 + 2 * dx / 3 + nx, y0 + 2 * dy / 3 + ny), (x1, y1)]


def cat(r):
    w, h = r(.19, .24), r(.16, .20)
    y, ear, eye = r(.33, .37), r(.12, .17), r(.08, .10)
    s = [arc(.5, y, w, h, a, a + 90) for a in (180, 270, 0, 90)]
    for m in (-1, 1):
        s += [curve(.5 + m * w * .95, y - h * .35, .5 + m * w * .85, y - h - ear * .7, m * .05),
              curve(.5 + m * w * .85, y - h - ear * .7, .5 + m * w * .3, y - h * .95, m * .05)]
        s += [arc(.5 + m * eye, y - .02, .035, .026, 180, 360), arc(.5 + m * eye, y - .02, .035, .026, 0, 180)]
        s += [curve(.5 + m * eye, y - .04, .5 + m * eye, y)]
        s += [curve(.5, y + .075, .5 + m * .055, y + .085, m * .3)]
        s += [curve(.5 + m * .08, y + .05 + .02 * k, .5 + m * r(.26, .33), y + .02 + .04 * k, m * r(-.08, .08)) for k in range(3)]
        s += [curve(.5 + m * w * .6, y + h * .85, .5 + m * r(.19, .23), .86, -m * r(.05, .15))]
        s += [arc(.5 + m * .1, .87, .07, .04, 180, 360)]
    s += [curve(.475, y + .045, .525, y + .045, -.15), curve(.5, y + .05, .5, y + .075)]
    s += [curve(.71, .82, .86, .62, r(.15, .3)), curve(.86, .62, .80, .50, -r(.2, .4))]
    s += [curve(.32, .89, .68, .89, .02), curve(.5, y - h * .95, .5, y - h * .6)]
    return s


def dog(r):
    w, h, y = r(.15, .18), r(.19, .22), r(.32, .35)
    drop, eye = r(.20, .28), r(.06, .08)
    s = [arc(.5, y, w, h, a, a + 90) for a in (180, 270, 0, 90)]
    for m in (-1, 1):
        s += [curve(.5 + m * w * .6, y - h * .8, .5 + m * (w + .09), y + drop - .12, -m * .25),
              curve(.5 + m * (w + .09), y + drop - .12, .5 + m * w * .97, y - .02, -m * .25)]
        s += [arc(.5 + m * eye, y - .05, .022, .026, 180, 360), arc(.5 + m * eye, y - .05, .022, .026, 0, 180)]
        s += [curve(.5 + m * (eye - .03), y - .10, .5 + m * (eye + .03), y - .10, -m * .2)]
        s += [curve(.5, y + .09, .5 + m * .075, y + .08, m * .3)]
        s += [curve(.5 + m * w * .6, y + h * .82, .5 + m * r(.18, .22), .78, -m * r(.02, .12))]
        s += [curve(.5 + m * .20, .78, .5 + m * .17, .91, m * .05), curve(.5 + m * .09, .72, .5 + m * .08, .91, m * .03)]
    s += [arc(.5, y + .035, .035, .024, 180, 360), arc(.5, y + .035, .035, .024, 0, 180), curve(.5, y + .06, .5, y + .09)]
    s += [curve(.475, y + .10, .5, y + .16, -.2), curve(.5, y + .16, .525, y + .10, -.2)]
    s += [curve(.5 - w * .65, y + h * .95, .5 + w * .65, y + h * .95, .12), curve(.5 - w * .7, y + h * 1.1, .5 + w * .7, y + h * 1.1, .12)]
    s += [curve(.5, y - h * .9, .5, y - h * .55), curve(.70, .76, .87, .58, r(.1, .3)), curve(.41, .80, .59, .80, r(-.2, -.1))]
    return s


def portrait(kind, seed, strokes=32):
    """One target drawing (strokes, 4, 2), a little different for every seed."""
    g = torch.Generator().manual_seed(seed)
    if kind == "random":
        return sim.random_strokes(strokes, gen=g)
    s = torch.tensor({"cat": cat, "dog": dog}[kind](lambda a, b: a + (b - a) * torch.rand(1, generator=g).item()))
    assert len(s) == 32, (kind, len(s))
    a, k = math.radians(8 * (torch.rand(1, generator=g).item() - .5)), 0.92 + 0.08 * torch.rand(1, generator=g).item()
    s = (s - .5) @ torch.tensor([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) * k
    s = s + .5 + 0.03 * (torch.rand(2, generator=g) - .5)
    return s[:strokes].clamp(0.04, 0.96)


def target_sets(n_arms, n_portraits, seed, strokes=32, file=None, start=0, every=1):
    """(A, P, T, 4, 2). Every arm gets the same mix in its own order, so that an easy drawing does not
    always fall on the same portrait number. `file`: .npy of (N, T, 4, 2) in page units; drawings start,
    start + every, .. are used."""
    g = torch.Generator().manual_seed(9000 + seed)
    if file:
        import numpy as np
        bank = torch.from_numpy(np.load(file, allow_pickle=False)[start::every, :strokes].copy()).float()
        return torch.stack([bank[torch.randperm(len(bank), generator=g)[torch.arange(n_portraits) % len(bank)]] for _ in range(n_arms)])
    mix = (["cat", "dog", "cat", "dog", "random"] * n_portraits)[:n_portraits]
    return torch.stack([torch.stack([portrait(mix[i], 100000 * seed + 100 * a + int(i), strokes)
                                     for i in torch.randperm(n_portraits, generator=g)]) for a in range(n_arms)])


# --- the experiment ---------------------------------------------------------------------------------
JEPAS = ("frozen", "jepa", "jepa_ft", "jepa_true")


def build(name, z, extra, a, dev):
    A = len(z)
    if name == "open":
        return None
    if name in JEPAS:
        m = JEPAModel(A, a.ckpt, dev, learn=("z", "weights") if name == "jepa_ft" else ("z",))
        m.learns = name in ("jepa", "jepa_ft")
        if name == "jepa_true":
            m.q = z.to(dev)
        return m
    if name in ("oracle", "oracle_z"):
        return OracleModel(z, extra if name == "oracle" else None, a.size, dev)
    return {"renderer": RendererModel, "strong": StrongRenderer, "play": PlayRenderer, "simfit": FittedSimulator}[name](A, a.size, dev)


def run(a, drawn_dev):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = dict(args=vars(a), wide_play=sim.WIDE, rows=[], fits=[])
    kw = dict(ahead=a.ahead, execute=a.execute, method=a.method, steps=a.steps)
    for seed in range(a.seed0, a.seed0 + a.seeds):
        # the same arms for every seed; the seed changes targets and noise
        g = torch.Generator().manual_seed(a.arm_seed)
        z = sim.sample_arms(a.arms, gen=g)
        extra = None if a.extra == "none" else Extra(a.extra, a.extra_mm, a.arms, g)
        want = target_sets(a.arms, a.portraits, seed, a.strokes, a.targets, a.start, a.every)
        log["true_z"] = z.tolist()  # for reading the results, never for the models
        for name in a.conditions:
            if name == "oracle_z" and extra is None:
                continue  # the same as the oracle
            dev = a.jepa_device if name in JEPAS else drawn_dev
            arm, wm, t0 = SimArm(z, extra, seed + 1, a.size), build(name, z, extra, a, dev), time.time()
            seen = []
            for p in range(a.portraits):
                photos, cmds = draw_portrait(arm, wm, want[:, p], device=dev, **(kw if wm else {}))
                page, own = drawing_error(arm._true, want[:, p])
                for i in range(a.arms):
                    log["rows"].append(dict(condition=name, seed=seed, arm=i, portrait=p + 1, page_mm=page[i], own_mm=own[i]))
                if wm is not None and wm.learns and p + 1 < a.portraits:
                    seen.append((photos.half(), cmds))
                    b, c, t = (torch.cat(x, 1) for x in zip(*[(s[:, :-1], k, s[:, 1:]) for s, k in seen]))
                    f = wm.update(b.float(), c, t.float(), seed=1000 * seed + p)
                    log["fits"].append(dict(condition=name, seed=seed, after_portrait=p + 1, **f))
                print(f"seed {seed} {name:9s} portrait {p + 1:2d}  page {torch.tensor(page).quantile(.5):.3f}  "
                      f"own {torch.tensor(own).quantile(.5):.3f} mm  {time.time() - t0:.0f}s", flush=True)
            (out / "log.json").write_text(json.dumps(log, indent=0))
    summary(out)
    plot(out)


def table(rows, key):
    """condition -> (arms, portraits), averaged over seeds."""
    d = {}
    for r in rows:
        d.setdefault(r["condition"], {}).setdefault((r["arm"], r["portrait"]), []).append(r[key])
    res = {}
    for c, v in d.items():
        A, P = max(k[0] for k in v) + 1, max(k[1] for k in v)
        res[c] = torch.tensor([[sum(v[i, p]) / len(v[i, p]) for p in range(1, P + 1)] for i in range(A)])
    return res


def summary(out):
    log = json.loads((Path(out) / "log.json").read_text())
    for key in ("page_mm", "own_mm"):
        t = table(log["rows"], key)
        P = next(iter(t.values())).shape[1]
        late = {c: v[:, P // 2:].mean(1) for c, v in t.items()}
        print(f"\n{key}: median over arms (10%-90% of arms); late = portraits {P // 2 + 1}-{P}")
        for c, v in t.items():
            q = late[c]
            print(f"  {c:9s} first {v[:, 0].quantile(.5):.3f}  late {q.quantile(.5):.3f} ({q.quantile(.1):.3f}-{q.quantile(.9):.3f})")
        for x, y in (("renderer", "oracle"), ("strong", "oracle"), ("play", "oracle"), ("open", "jepa"), ("renderer", "jepa"), ("renderer", "jepa_ft"), ("frozen", "jepa")):
            if x in t and y in t:
                d = late[x] - late[y]
                print(f"  {x} minus {y}: median {d.quantile(.5):+.3f} mm, {(d > 0).sum()} of {len(d)} arms above 0")


STYLE = dict(open=("Open loop", "#8a8a86"), frozen=("Frozen JEPA", "#eda100"), renderer=("Refitted renderer (control)", "#2a78d6"),
             jepa=("JEPA, z refitted", "#e34948"), jepa_ft=("JEPA, z + weights", "#4a3aa7"), oracle=("Oracle", "#1baf7a"),
             strong=("Stronger calibration", "#e87ba4"), simfit=("Simulator equations, z fitted", "#eb6834"),
             play=("Calibration + 2 play numbers", "#a0522d"), jepa_true=("JEPA told the true z", "#f0a3a2"),
             oracle_z=("Oracle without the extra error", "#008300"))


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    log = json.loads((Path(out) / "log.json").read_text())
    t, a = table(log["rows"], "page_mm"), log["args"]
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=150)
    ends = []
    for c, v in t.items():
        name, col = STYLE[c]
        x, m = range(1, v.shape[1] + 1), v.quantile(.5, 0)
        ax.fill_between(x, v.quantile(.25, 0), v.quantile(.75, 0), color=col, alpha=.12, lw=0)
        ax.plot(x, m, color=col, lw=2, marker="o", ms=4, label=name)
        ends.append([m[-1].item(), name, col, m[-1].item()])
    top = ax.get_ylim()[1]
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + .045 * top)
    for y, name, col, at in ends:
        ax.plot([v.shape[1] + .12, v.shape[1] + .45], [at, y], color=col, lw=1.2, clip_on=False)
        ax.text(v.shape[1] + .55, y, name, color="#333330", fontsize=8.5, va="center")
    ax.set(xlabel="Portrait number", ylabel="Distance from the target drawing (mm)", ylim=(0, top), xlim=(.8, v.shape[1] + .1),
           xticks=list(range(1, v.shape[1] + 1)))
    play = "wide (x 1.8, y 3.0 mm)" if log.get("wide_play") else "default (1.0 mm)"
    ax.set_title(f"Line: median of {len(v)} arms, {a['seeds']} seed{'s' * (a['seeds'] > 1)} each. Band: middle half of the arms.\n"
                 f"Gear play: {play}. Error outside the arm model: {a['extra']}" + (f", {a['extra_mm']} mm" if a["extra"] != "none" else ""),
                 fontsize=9, loc="left", color="#555550")
    ax.grid(axis="y", color="#e6e6e2", lw=.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=.08, right=.74, top=.87, bottom=.12)
    fig.savefig(Path(out) / "error_by_portrait.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/learn/renderer")
    ap.add_argument("--plot", help="only redraw the plot and print the summary of a finished run")
    ap.add_argument("--conditions", nargs="+", default=["open", "renderer", "oracle"], choices=list(STYLE))
    ap.add_argument("--ckpt")
    ap.add_argument("--targets", help=".npy of (N, strokes, 4, 2) in page units; without it, procedural cats and dogs")
    ap.add_argument("--start", type=int, default=0, help="first drawing to use. train_wm.py trains on 0-299: use 300 for a JEPA")
    ap.add_argument("--every", type=int, default=5, help="use every n-th drawing of --targets")
    ap.add_argument("--arms", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--arm-seed", type=int, default=4242)
    ap.add_argument("--portraits", type=int, default=10)
    ap.add_argument("--strokes", type=int, default=32)
    ap.add_argument("--extra", default="ripple", choices=["none", "ripple", "click"])
    ap.add_argument("--extra-mm", type=float, default=0.6)
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--ahead", type=int, default=5)
    ap.add_argument("--execute", type=int, default=5, help="strokes drawn before planning again")
    ap.add_argument("--method", default="gd", choices=["gd", "cem", "mix"])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--jepa-device", default="cpu", help="for a small JEPA the CPU is about 7 times faster than MPS")
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    if dev == "mps":  # stay under about 1.5 GB on the GPU: this machine is short of memory
        torch.mps.set_per_process_memory_fraction(1.5e9 / torch.mps.recommended_max_memory())
    if a.targets and not a.plot and a.start < 300 and set(JEPAS) & set(a.conditions):
        ap.error("train_wm.py learns from drawings 0-299 of prep_catdog: add --start 300 --every 1")
    if a.plot:
        summary(a.plot)
        plot(a.plot)
    else:
        run(a, dev)
