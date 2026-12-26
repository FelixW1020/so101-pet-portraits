"""A model of how this arm's joints stick, lag and give on the glass, fitted to its own recorded drawings.

    $PY joints_model.py fit out/A out/B ...      # -> joints_model.json, with the error on lines it was not fitted to

Each joint: the servo pulls in proportion to goal minus place (deg). It stands still until the pull passes `stick`, moves while
it passes `rub`, at a speed of (pull - rub) / lag. Gravity and the glass add to the pull; more load rubs more. The glass is a spring
under the tip, because pencil and jaws give. Everything is in degrees of servo pull, as all four motors are the same."""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
import geom  # noqa: E402
from page import Setup  # noqa: E402

HERE = Path(__file__).resolve().parent
FILE = HERE / "joints_model.json"
DT = 0.005
#         pull of gravity (lift elbow wrist) | rub (4)          | stick/rub | rub per load | lag s (pan, others) | glass deg/cm2 | slope of gravity with reach (3) | delay s
START = np.array([-.3, 1.2, .1,               .35, .3, .5, .25,   1.4,        .15,           .06, .06,             8.0,            0, 0, 0,                          .03])
WIDTH = np.array([.6, .8, .4,                 .15, .2, .3, .15,   .3,         .15,           .03, .03,             6.0,            .1, .1, .05,                      .02])
LOW = np.array([-4, -4, -3,                   .02, .02, .02, .02, 1.0,        0,             .01, .01,             .5,             -.5, -.5, -.5,                    0.0])
HIGH = np.array([4, 5, 3,                     1.5, 1.5, 2, 1.5,   3.0,        .8,            .3, .3,               60,             .5, .5, .5,                       .10])
NAMES = "pull_lift pull_elbow pull_wrist rub_pan rub_lift rub_elbow rub_wrist stick rub_load lag_pan lag glass slope_lift slope_elbow slope_wrist delay".split()


def jac(q, pen):
    """(N, 5) deg -> tip (N, 3) cm and its change per degree of the first four joints (N, 3, 4)"""
    q = np.atleast_2d(np.asarray(q, float)); p = geom.pen_tip(q, pen)[0]
    d = np.stack([(geom.pen_tip(q + 0.2 * np.eye(5)[j], pen)[0] - geom.pen_tip(q - 0.2 * np.eye(5)[j], pen)[0]) / 0.4 for j in range(4)], -1)
    return p, d


class Lines:
    """Recorded lines on one time grid: goals, readings, and the tip's height over the glass near the goals."""

    def __init__(self, runs):
        G, M, W, H, J, X, R, self.name = [], [], [], [], [], [], [], []
        for run in runs:
            l = json.loads((Path(run) / "log.json").read_text()); keys = {f.name for f in dataclasses.fields(Setup)}
            s = Setup(**{k: v for k, v in l["setup"].items() if k in keys})
            for n, a in enumerate(l["strokes"]):
                ph = np.array(a["phase"]); on = np.flatnonzero(np.isin(ph, ["across", "down", "draw"]))
                if (ph == "draw").sum() < 8:
                    continue
                t, g, m = np.array(a["t"])[on], np.array(a["sent_deg"])[on], np.array(a["measured_deg"])[on]; T = np.arange(t[0], t[-1], DT)
                f = lambda y: np.stack([np.interp(T, t, y[:, j]) for j in range(y.shape[1])], 1)
                g, m = f(g), f(m); tip, D = jac(m, s.pen); xy = s.to_page(tip[:, :2])
                glass = s.aim(xy, np.zeros(len(xy)))[:, 2]                         # where the encoders see the tip at first touch
                G.append(g[:, :4]); M.append(m[:, :4]); H.append(tip[:, 2] - glass); J.append(D); R.append(np.hypot(tip[:, 0], tip[:, 1]) - 27)
                W.append(np.interp(T, t, (ph[on] == "draw").astype(float)) > .5); X.append(tip[:, :2]); self.name.append(f"{Path(run).name} line {n + 1}")
        n = max(map(len, G)); pad = lambda a: np.stack([np.concatenate([x, np.repeat(x[-1:], n - len(x), 0)]) for x in a])
        self.g, self.m, self.h, self.J, self.r, self.x = map(pad, (G, M, H, J, R, X))
        self.w = np.stack([np.r_[w, np.zeros(n - len(w), bool)] for w in W])

    def pick(self, k):
        o = object.__new__(Lines); o.name = [self.name[i] for i in k]
        for a in "g m h J r x w".split():
            setattr(o, a, getattr(self, a)[k])
        return o


def step(q, moving, goal, P, h, Jh, r):
    """One DT. q (..., 4) places; P (..., 16) numbers; h: height of the tip over the glass, cm; Jh: its change per degree."""
    push = np.maximum(0, -h)[..., None] * P[..., 11:12] * Jh                       # the glass pushes the joints up, by their lever
    load = push.copy(); load[..., 1:] += P[..., 0:3] + P[..., 12:15] * r[..., None]
    pull = goal - q + load; rub = P[..., 3:7] + P[..., 8:9] * np.abs(load)
    moving = np.where(moving, np.abs(pull) > rub, np.abs(pull) > rub * P[..., 7:8])
    lag = np.concatenate([P[..., 9:10], np.repeat(P[..., 10:11], 3, -1)], -1)
    v = np.sign(pull) * np.maximum(0, np.abs(pull) - rub) * moving
    return q + v * (1 - np.exp(-DT / lag)), moving


def replay(L, P):
    """The recorded goals through the model. P (K, 16) -> places (K, lines, steps, 4)"""
    K, (B, N) = len(P), L.g.shape[:2]; p = P[:, None, :]
    q = np.broadcast_to(L.m[None, :, 0], (K, B, 4)).copy(); moving = np.zeros(q.shape, bool); out = np.empty((K, B, N, 4), np.float32)
    late = np.round(P[:, 15] / DT).astype(int)
    for i in range(N):
        goal = L.g[:, np.maximum(0, i - late)].transpose(1, 0, 2)
        h = L.h[None, :, i] + ((q - L.m[None, :, i]) * L.J[None, :, i, 2]).sum(-1)     # near the recorded place
        q, moving = step(q, moving, goal, p, h, L.J[None, :, i, 2], L.r[None, :, i]); out[:, :, i] = q
    return out


def miss(L, out):
    """mm the modelled tip is off sideways over the drawn part, per candidate and line"""
    d = np.einsum("kbnj,bnaj->kbna", out - L.m[None], L.J[:, :, :2]) * 10
    return np.sqrt(((d ** 2).sum(-1) * L.w).sum(-1) / L.w.sum(-1))


def fit(L, rounds=60, many=48, seed=0, say=print):
    rng = np.random.default_rng(seed); mu, sd, best = START.copy(), WIDTH.copy(), (np.inf, START)
    for k in range(rounds):
        P = np.clip(mu + sd * rng.normal(size=(many, 16)), LOW, HIGH); P[0] = best[1]
        out = replay(L, P); joints = (np.abs(out - L.m[None]) * L.w[None, :, :, None]).sum((1, 2)) / L.w.sum()
        cost = miss(L, out).mean(1) + 0.5 * joints.sum(1); o = np.argsort(cost)
        if cost[o[0]] < best[0]:
            best = cost[o[0]], P[o[0]].copy()
        top = P[o[:many // 5]]; mu, sd = 0.3 * mu + 0.7 * top.mean(0), 0.3 * sd + 0.7 * top.std(0) + 0.002 * WIDTH
        if k % 15 == 14:
            say(f"  round {k + 1}: {best[0]:.3f}")
    return best[1]


if __name__ == "__main__":
    if sys.argv[1:2] != ["fit"] or len(sys.argv) < 3:
        raise SystemExit(__doc__)
    L = Lines(sys.argv[2:]); n = len(L.name); out = np.arange(n) % 4 == 3; A, B = L.pick(np.flatnonzero(~out)), L.pick(np.flatnonzero(out))
    P = fit(A); still = lambda X: np.sqrt((((np.einsum("bnj,bnaj->bna", X.g - X.m, X.J[:, :, :2]) * 10) ** 2).sum(-1) * X.w).sum(-1) / X.w.sum(-1))
    a, b = miss(A, replay(A, P[None]))[0], miss(B, replay(B, P[None]))[0]
    print(f"{n} lines. The tip's place sideways: model off by {a.mean():.2f} mm on the fitted lines, {b.mean():.2f} mm on {len(b)} others (the goals themselves: {still(B).mean():.2f} mm)")
    print({k: round(float(v), 3) for k, v in zip(NAMES, P)})
    FILE.write_text(json.dumps(dict(zip(NAMES, map(float, P))) | {"runs": [Path(r).name for r in sys.argv[2:]], "off_mm_unseen": round(float(b.mean()), 2)}, indent=1) + "\n")
