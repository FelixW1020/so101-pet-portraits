"""Keeps the pen on its line although the joints stick: used by rig.py for lines on the iPad (`draw.py paper ... --steady`).

Four parts, 50 times a second:
 lead    the goals run ahead by the time the arm trails them
 rub     each joint's goal is pushed on, in the direction it is to move, by what friction holds back
 slide   pressing pushes the tip outwards: the goal is drawn back in proportion to how deep it lies under the glass
 pull    the joints are read, and what the tip is still off sideways is corrected (a part at once, the rest over time)

    $PY steady.py tune [seconds]      # finds the numbers in the model of the joints (joints_model.py) -> steady.json
    $PY steady.py learn out/RUN       # how pencil and jaws give, from a drawing made with this grip -> steady.json
    $PY steady.py test                # with friction, load and delay unlike the model's; then through rig.py on a pretend arm
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
import draw  # noqa: E402
import geom  # noqa: E402
import joints_model as jm  # noqa: E402
from page import SIZE, Setup  # noqa: E402

HERE = Path(__file__).resolve().parent
FILE = HERE / "steady.json"
RATE = draw.RATE
NAMES = "part rest part_out rest_out rub_pan rub_lift rub_elbow rub_wrist soft lead slide press".split()
#                part  rest/s  the same outwards  rub deg (pan lift elbow wrist)  soft deg/s  lead s  slide cm/cm  press cm
START = np.array([.5,  3.0,  .2,  1.5,  .35, .2, .3, .1,                 1.5,        .06,   .7,          .55])
WIDTH = np.array([.3,  2.0,  .2,  1.0,  .15, .15, .2, .1,                  1.0,        .03,   .3,          .08])
LOW = np.array([0,     0,    0,   0,    0, 0, 0, 0,                      .3,         0,     0,           .4])
HIGH = np.array([1.2,  15,   1.2, 15,   .8, .8, 1.5, .8,                 6,          .16,   1.6,         .7])
OFF = np.array([0,     0,    0,   0,    0, 0, 0, 0,                      1.0,        0,     0,           .6])       # what the arm did until 26 Dec
MOST_CM, MOST_DEG = 1.5, 5.5     # the most the pull may add up to sideways, and the most any joint's goal may be moved
DEEPEST = 0.75                   # cm under first touch: no goal deeper than this (0.4 mm of rounding aside). Felix allowed 0.8; 8.5 mm was tried on 26 Dec and left streaks


def nudge(rest, off, speed, depth, M, out, n):
    """rest (..., 2): what was added up so far; off (..., 2): cm the tip is short of its place, forward and left; speed (..., 4):
    deg/s the joints are to move at; depth (...,): cm the goal lies under the glass; M (..., 4, 2): joint degrees per cm;
    out (..., 2): the outward direction; n (..., 12): NAMES. -> rest, degrees to add to the four goals"""
    far = (off * out).sum(-1, keepdims=True) * out; side = off - far
    rest = np.clip(rest + (n[..., 1:2] * side + n[..., 3:4] * far) / RATE, -MOST_CM, MOST_CM)
    cm = n[..., 0:1] * side + n[..., 2:3] * far + rest - n[..., 10:11] * depth[..., None] * out
    add = (M @ cm[..., None])[..., 0] + n[..., 4:8] * np.tanh(speed / n[..., 8:9])
    return rest, np.clip(add, -MOST_DEG, MOST_DEG)


def not_deeper(goal_h, add, up):
    """Shrinks what is added where it would put a goal deeper than DEEPEST. goal_h (...,): cm of the planned goal over the glass"""
    down = -(add * up).sum(-1); room = np.maximum(0, goal_h + DEEPEST)
    return add * np.where(down > room, room / np.maximum(down, 1e-9), 1.0)[..., None]


class Guide:
    """What nudge() needs along one planned stroke."""

    def __init__(self, tr, s: Setup):
        self.tr, self.s = tr, s; n = len(tr.deg); on = ~np.isnan(tr.want[:, 0])
        self.on = on; xy, h = np.nan_to_num(tr.want[:, :2], nan=.5), np.where(on, tr.want[:, 2], 1.0)
        self.h = h; self.depth = np.maximum(0, -h); self.lift = tr.phase == "up"
        self.speed = np.gradient(tr.deg[:, :4], 1 / RATE, axis=0)
        want = s.aim(xy, np.maximum(0, h))                                       # where the encoders should see the tip
        place, self.give = self.bend(s, xy); want[:, :2] -= place
        self.want, self.glass = want[:, :2], s.aim(xy, np.zeros(n))[:, 2]
        self.ref, _ = geom.solve(want[:, :3], s.tilt_at(np.maximum(0, h)), s.pen)
        _, self.J = jm.jac(np.where(np.isnan(self.ref), tr.deg, self.ref), s.pen)
        A = np.concatenate([self.J, np.broadcast_to([0, 1.0, 1.0, 1.0], (n, 1, 4))], 1)      # forward, left, up, and the pen's angle
        self.M = np.linalg.inv(A)[:, :, :2]                                      # joint degrees that move the tip 1 cm forward / left, height and angle kept
        self.H = np.linalg.inv(A)[:, :, 2]                                       # and 1 cm up
        self.out = want[:, :2] / np.linalg.norm(want[:, :2], axis=1, keepdims=True)

    @staticmethod
    def bend(s, xy):
        """Where the ink lies, seen from where the encoders put the tip, cm forward and left: at each point (N, 2) with the pencil just
        touching, and (2,) per cm the encoders see the tip under the glass. They cannot see pencil and jaws give. From learn()."""
        b = np.asarray(json.loads(FILE.read_text()).get("bend", np.zeros((2, 4))) if FILE.exists() else np.zeros((2, 4)), float) / (SIZE * 10)
        return s.to_table(xy + np.c_[np.ones(len(xy)), xy - .5] @ b[:, :3].T) - s.to_table(xy), s.to_table(np.array([.5, .5]) + b[:, 3]) - s.to_table(np.array([.5, .5]))


class Steer:
    """rig.py asks it for every goal of one line."""

    def __init__(self, tr, s, n, height):
        self.g, self.s, self.n, self.height = Guide(tr, s), s, n, height; self.tr, self.lead = tr, int(round(n[9] * RATE))
        self.rest, self.add, self.last, self.fade, self.off = np.zeros(2), np.zeros(4), int(np.flatnonzero(self.g.on)[-1]), 1.0, np.zeros(2)

    def goal(self, k, now):
        """k: which goal; now: the joints as just read, motor units (None while travelling) -> motor units"""
        g, n = self.g, self.n
        if now is None:
            self.fade = max(0.0, self.fade - 1 / RATE) if k > self.last else 1.0
            return self.units(self.tr.deg[k], self.add * self.fade) if self.add.any() else self.tr.raw[k]
        i = min(k + self.lead, self.last); on = g.h[i] < 0
        tip = geom.pen_tip(geom.unraw(now)[None], self.s.pen)[0][0]
        off = (g.want[k] - tip[:2] - max(0.0, g.glass[k] - tip[2]) * g.give) * (g.h[k] < .8)
        if g.lift[k]:                                         # leaving the glass: what was corrected so far is held, or the pencil springs away and leaves a streak
            _, add = nudge(self.rest, self.off, g.speed[i] * on, g.depth[i], g.M[k], g.out[k], n)
        else:
            self.off = off; self.rest, add = nudge(self.rest, off, g.speed[i] * on, g.depth[i], g.M[k], g.out[k], n)
        self.add = not_deeper(np.array(g.h[i]), add, g.J[k, 2])
        return self.units(self.tr.deg[i], self.level(self.tr.deg[i], self.add, g.h[i], g.H[k]))

    def level(self, q, add, h, H):
        """Several degrees of correction bend the straight-line sums: near the arm they lifted the goal by 2 mm and the pencil
        off the glass (cat, 26 Dec). Puts the goal back to its planned height h."""
        s, s0 = self.s, add
        for _ in range(3):
            tip = geom.pen_tip(np.r_[q[:4] + add, q[4]][None], s.pen)[0]; off = h - float(tip[0, 2] - s.plane(s.to_page(tip[:, :2]))[0])
            add = add + H * off
        return add if np.abs(add - s0).max() < 1.5 else s0

    def units(self, q, add):
        for _ in range(6):
            p = q.copy(); p[:4] = np.clip(p[:4] + add, geom.LIM[:, 0], geom.LIM[:, 1]); r = draw.height_first(p[None], self.s)[0]
            if self.height(r) >= -DEEPEST - .04:
                return r
            add = add * .8
        return draw.height_first(q[None], self.s)[0]


def pretend(guides, plants, n, rng, noise=True):
    """The strokes through the model of the joints. guides: (B); plants (B, 16); n (K, 12) -> tip off its reference (K, B, T, 3) cm, on (B, T)"""
    K, B = len(n), len(guides); held = 0.0; T = max(int(g.on.sum()) for g in guides); F = []
    for g in guides:
        i = np.flatnonzero(g.on); i = np.r_[i, np.repeat(i[-1], T - len(i))]
        F.append((g.tr.deg[i, :4], g.ref[i, :4], g.J[i], g.M[i], g.out[i], g.speed[i] * (np.r_[True, np.diff(i) > 0])[:, None], g.h[i], np.hypot(*g.want[i].T) - 27, g.want[i], np.broadcast_to(g.give, (T, 2)), g.lift[i]))
    deg, ref, J, M, out, speed, h, reach, want, give, lift = (np.stack(x) for x in zip(*F)); live = np.arange(T)[None] < np.array([g.on.sum() for g in guides])[:, None]
    P = plants[None]; p10 = n[:, None]; lead = np.round(n[:, 9] * RATE).astype(int); sub = int(round(1 / RATE / jm.DT))
    q = deg[None, :, 0] + np.concatenate([np.zeros((B, 1)), plants[:, :3]], 1)[None] + rng.normal(0, .25, (1, B, 4)); q = np.broadcast_to(q, (K, B, 4)).copy()
    moving = np.zeros(q.shape, bool); rest = np.zeros((K, B, 2)); tip = np.empty((K, B, T, 3), np.float32); past = [deg[None, :, 0] + 0 * q] * 6; kk = np.arange(K)
    late = np.round(plants[:, 15] / jm.DT).astype(int); zero = rng.normal(0, .02, (1, B, 2)) if noise else 0
    wander = np.cumsum(rng.normal(0, .025, (T, 1, B)), 0) if noise else np.zeros((T, 1, 1)); wander -= np.stack([wander[max(0, t - 8):t + 1].mean(0) for t in range(T)])      # cm: the pencil sticks and slips on the glass, unseen by the joints but for its push
    dpress = n[:, 11][:, None] - .6                                               # planned with 0.6 cm of press; this candidate wants another
    for t in range(T):
        d = q - ref[None, :, t]; Jt = J[None, :, t]
        read = np.round((q + (rng.normal(0, .06, q.shape) if noise else 0)) / .0879) * .0879 - ref[None, :, t]
        off = -(np.einsum("kbj,bij->kbi", read, J[:, t, :2])) + zero - np.maximum(0, -(read * Jt[:, :, 2]).sum(-1) - np.maximum(0, h[None, :, t]))[..., None] * give[None, :, t]      # the ink is short of its line by this
        i = np.minimum(t + lead, T - 1); below = np.maximum(0, -h[:, i].T) / .6
        g0 = deg[:, i].transpose(1, 0, 2) - below[..., None] * dpress[..., None] * J[:, i, 2].transpose(1, 0, 2) / (J[:, i, 2].transpose(1, 0, 2) ** 2).sum(-1, keepdims=True)
        depth = below * n[:, 11][:, None]; near = h[None, :, t] < .8
        off = np.where(lift[None, :, t, None], held, off * near[..., None]); held = off
        r2, add = nudge(rest, off, speed[:, i].transpose(1, 0, 2) * (h[:, i].T < 0)[..., None], depth, M[None, :, t], out[None, :, t], p10)
        rest = np.where(lift[None, :, t, None], rest, r2); add = not_deeper(np.where(h[:, i].T < 0, -depth, h[:, i].T), add, Jt[:, :, 2])
        goal = np.round((g0 + add) / .0879) * .0879; past = past[1:] + [goal]
        for u in range(sub):
            back = np.ceil((late - u) / sub).clip(0, 5).astype(int); G = goal if not back.any() else np.stack([past[5 - b][:, j] for j, b in enumerate(back)], 1)
            hh = (( q - ref[None, :, t]) * Jt[:, :, 2]).sum(-1) + np.maximum(0, h[None, :, t]) * 0
            hh = hh + np.maximum(0, h[None, :, t]) + wander[t] * (h[None, :, t] < 0)                               # ref is on the glass or at the planned height above it
            q, moving = jm.step(q, moving, G, P, hh, Jt[:, :, 2], reach[None, :, t])
        d = q - ref[None, :, t]; z = (d * J[None, :, t, 2]).sum(-1) + np.maximum(0, h[None, :, t]); tip[:, :, t, 2] = z
        tip[:, :, t, :2] = np.einsum("kbj,bij->kbi", d, J[:, t, :2]) + want[None, :, t] + np.maximum(0, -z)[..., None] * give[None, :, t]     # the ink
    return tip, live, want, h


def score(tip, live, want, h, every=2):
    """Per candidate and line: mm the ink lies off its line, mm the line lies off the ink, ink length / line length, share of the line drawn in the air"""
    K, B, T, _ = tip.shape; ink = (tip[..., 2] < 0) & live[None]; w = want[:, ::every][None]; drawn = (h < 0) & live
    d = np.sqrt(((tip[:, :, ::every, None, :2] - w[:, :, None]) ** 2).sum(-1)) * 10; i, dw = ink[:, :, ::every], drawn[:, ::every][None]
    a = np.where(dw[:, :, None], d, 99).min(3); b = np.where(i[..., None], d, 99).min(2)
    a = np.sqrt((np.minimum(a, 30) ** 2 * i).sum(-1) / np.maximum(1, i.sum(-1))); b = np.sqrt((np.minimum(b, 30) ** 2 * dw).sum(-1) / dw.sum(-1))
    go = lambda x, m: (np.linalg.norm(np.diff(x[..., :2], axis=-2), axis=-1) * m[..., 1:]).sum(-1)
    return a, b, go(tip, ink) / go(want[None], drawn[None]), 1 - (ink & drawn[None]).sum(-1) / drawn.sum(-1)[None]


def lines(files, s, speed=36.0, most=None):
    c = np.concatenate([np.load(f).astype(float) for f in files]); c = c[:, :, :2]; out = []
    for x in c[:most]:
        try:
            out.append(Guide(draw.plan(x, s, "paper", speed=speed, press=.6), s))
        except draw.Refused:
            pass
    return out


def plants(B, rng, wild=1.0):
    m = json.loads(jm.FILE.read_text()); p = np.array([m[k] for k in jm.NAMES]); P = np.broadcast_to(p, (B, 16)).copy()
    P[:, 3:7] *= np.exp(rng.normal(0, .25 * wild, (B, 4))); P[:, 0:3] += rng.normal(0, .25 * wild, (B, 3)); P[:, 7] = 1 + np.abs(rng.normal(0, .25 * wild, B))
    P[:, 8:12] *= np.exp(rng.normal(0, .2 * wild, (B, 4))); P[:, 15] = np.clip(P[:, 15] + rng.uniform(0, .02 * wild, B), 0, .09)
    return P


def learn(run):
    """bend, from a recorded drawing: where the iPad felt the pencil against where the encoders had it"""
    import dataclasses
    l = json.loads((Path(run) / "log.json").read_text()); s = Setup(**{k: v for k, v in l["setup"].items() if k in {f.name for f in dataclasses.fields(Setup)}}); e = np.asarray(s.eye); A, D, had = [], [], 0
    for n, a in enumerate(l["strokes"], 1):
        f = Path(run) / f"{n:02d}_stroke.strokes.json"
        if not f.exists():
            continue
        ink = json.loads(f.read_text()); new, had = [np.array([[p[0], p[1], p[4] / 1000] for p in k]) for k in ink[had:] if len(k) > 1], len(ink)       # each file holds the page so far
        if not new:
            continue
        p = np.concatenate(new); p = p[np.r_[True, np.diff(p[:, 2]) > 0]]; t, ph = np.array(a["t"]), np.array(a["phase"]); tip = geom.pen_tip(np.array(a["measured_deg"]), s.pen)[0]; xy = s.to_page(tip[:, :2])
        for _ in range(4):
            xy = s.to_page(tip[:, :2] - (e[:, 0] + xy @ e[:, 1:].T))
        deep = np.maximum(0, s.aim(xy, np.zeros(len(xy)))[:, 2] - tip[:, 2]); on = np.isin(ph, ["down", "draw", "up"]); best = None
        for off in np.arange(-.3, .8, .02):                    # the iPad's clock against the arm's
            tt = t[on] - t[ph == "draw"][0] + off + p[0, 2]; ok = (tt > p[0, 2]) & (tt < p[-1, 2])
            if ok.sum() < 6:
                continue
            q = np.stack([np.interp(tt[ok], p[:, 2], p[:, j]) for j in (0, 1)], 1); d = (q - xy[on][ok]) * SIZE * 10; v = (d - np.outer(deep[on][ok], [0, 8.6])).std(0).sum() + .3 * abs(off - .46)
            if best is None or v < best[0]:
                best = v, q, d, deep[on][ok]
        if best:
            A.append(np.c_[np.ones(len(best[1])), best[1] - .5, best[3]]); D.append(best[2])
    from scipy.optimize import least_squares
    A, D = np.concatenate(A), np.concatenate(D); b = np.array([least_squares(lambda v: A @ v - D[:, j], np.zeros(4), loss="soft_l1", f_scale=.7).x for j in (0, 1)]); r = np.abs(D - A @ b.T)
    print(f"{len(A)} readings; ink minus encoders, mm = const, x, y, depth cm: {b.round(2).tolist()}; left: median {np.median(r, 0).round(2)}, 90 % within {np.percentile(r, 90, 0).round(2)}")
    FILE.write_text(json.dumps(json.loads(FILE.read_text()) | {"bend": b.round(3).tolist(), "bend_from": Path(run).name}, indent=1) + "\n")


def cost(sc):
    a, b, l, air = sc
    return (a + b + 4.0 * np.abs(l - 1) + 15 * air).mean(1) + 0.3 * (a + b).max(1) / 3


SAID = HERE.parent / "runs/speech/said"


def setup():
    s = Setup.load(); draw.FLOOR = draw.FLOOR_IPAD
    return s


def tune(seconds=60, seed=0):
    s = setup(); rng = np.random.default_rng(seed); G = lines([SAID / "1226_000414/strokes.npy", SAID / "1225_081902/strokes.npy"], s); print(len(G), "lines to practise on")
    mu, sd, best = START.copy(), WIDTH.copy(), None; t0 = time.time(); k = 0
    while time.time() - t0 < seconds:
        n = np.clip(mu + sd * rng.normal(size=(24, 12)), LOW, HIGH); n[0] = np.clip(mu, LOW, HIGH)
        g = [G[i] for i in rng.choice(len(G), 14, replace=False)]
        c = cost(score(*pretend(g, plants(len(g), rng), n, rng))); o = np.argsort(c)[:6]
        mu, sd = .4 * mu + .6 * n[o].mean(0), .4 * sd + .6 * n[o].std(0) + .01 * WIDTH; k += 1
        if k % 10 == 0:
            print(f"  round {k}: {c[0]:.2f}  best {c[o[0]]:.2f}", np.round(mu, 2).tolist(), flush=True)
    old = json.loads(FILE.read_text()) if FILE.exists() else {}
    FILE.write_text(json.dumps(old | {a: round(float(b), 4) for a, b in zip(NAMES, np.clip(mu, LOW, HIGH))}, indent=1) + "\n")


def numbers():
    m = json.loads(FILE.read_text()); return np.array([m[k] for k in NAMES])


def test():
    s = setup(); G = lines([SAID / "1225_092158/strokes.npy", SAID / "1225_081901/strokes.npy"], s); n = np.stack([OFF, numbers()]); ok = True
    print(len(G), "lines of two other animals; mm the ink is off the line | the line off the ink | ink length / line length | drawn in the air")
    for name, wild in (("joints like the model's", 0.0), ("joints as unlike as in the tuning", 1.0), ("twice as unlike", 2.0)):
        rng = np.random.default_rng(5); a, b, l, air = score(*pretend(G, plants(len(G), rng, wild), n, rng))
        for i, w in enumerate(("before", "steady")):
            print(f"  {name:34s} {w}: {np.sqrt((a[i]**2).mean()):.2f} (worst line {a[i].max():.1f}) | {np.sqrt((b[i]**2).mean()):.2f} | {np.median(l[i]):.2f} (worst {l[i].max():.2f}) | {air[i].mean() * 100:.1f} %")
        ok &= bool(a[1].mean() < a[0].mean() / 2 and l[1].max() < 3)
    ok &= through_rig(s) & missing_ink(); print("pass" if ok else "FAIL"); sys.exit(not ok)


def missing_ink():
    """A line the iPad did not feel is drawn again, twice at most; one it did feel is not."""
    import check
    R, _, fresh, _ = check.pretend(); c = draw.scribbles(3); r, _ = fresh(); s = r.s; trajs = [draw.plan(k, s, "paper") for k in c]; calls, ink = [], []

    class Pad:
        clear = staticmethod(lambda name="": ink.clear())
        strokes = staticmethod(lambda: list(ink))
        page = staticmethod(lambda path=None: (None, ""))

    class Book:
        out, add, save = Path("."), staticmethod(lambda *a: None), staticmethod(lambda: None)

    def stroke(tr, shot=None, gap=None):
        i = next(j for j, t in enumerate(trajs) if t is tr); calls.append(i)
        ink.append(draw.bezier(c[i], 50) if i == 0 or i == 1 and calls.count(1) == 2 else np.full((3, 2), .5)); return shot(), None
    r.stroke, r.goto = stroke, lambda *a, **k: None
    R.session(r, trajs, c, [{}] * 3, {}, Book, Pad, say=lambda *_: None); good = calls == [0, 1, 1, 2, 2, 2]
    print(f"  {'pass' if good else 'FAIL'}  lines the iPad did not feel are drawn again: {calls}"); return good


def through_rig(real, n=8):
    """The same, but by rig.py itself, every stop active, on a pretend arm with these joints."""
    import check
    ok, first = True, 0

    class Bus(check.PretendBus):
        P, wet, trace = None, True, None

        def step(self, dt):
            for _ in range(max(1, int(round(dt / jm.DT)))):
                g = geom.unraw(self.g5())[None, :4]; self.late = (self.late + [g])[-8:]; q5 = np.r_[self.y, geom.ROLL][None]; tip, J = jm.jac(q5, self.s.pen)
                h = tip[:, 2] - self.s.aim(self.s.to_page(tip[:, :2]), np.zeros(1))[:, 2]; back = min(len(self.late), int(round(self.P[15] / jm.DT)) + 1)
                q, m = jm.step(self.y[None], self.moving[None], self.late[-back], self.P[None], h, J[:, 2], np.hypot(*tip[0, :2])[None] - 27); self.y, self.moving = q[0], m[0]
                self.x = self.y; self.trace.append((*tip[0, :2], h[0]))
    R, _, fresh, _ = check.pretend(); raws = np.load(SAID / "1225_092158/strokes.npy").astype(float)[:n, :, :2]
    for name, num in (("before", None), ("steady", numbers())):
        rng = np.random.default_rng(3); off, back, stops = [], [], 0
        for c in raws:
            r, b = fresh(bus=Bus, sag=(0.0,) * 4); s = r.s
            for k in ("fwd left turn surface tilt lean pen paper_z paper_m eye trim pen_measured paper_measured screen".split()):
                setattr(s, k, getattr(real, k))
            tr = draw.plan(c, s, "paper", speed=36.0, press=.6 if num is None else float(num[-1])); b.P, b.late, b.trace = plants(1, rng)[0], [], []
            b.goal.update({j: int(v) for j, v in zip(geom.kin.ARM, tr.raw[0])}); r.arm.goal = dict(b.goal); b.y = geom.unraw(tr.raw[0])[:4] + np.r_[0, b.P[:3]]; b.x = b.y; b.moving = np.zeros(4, bool); r.hold, r.steady = False, num
            try:
                r.stroke(tr)
            except R.Stop as e:
                stops += 1; print("   stopped:", str(e)[:150]); continue
            t = np.array(b.trace); t = t[t[:, 2] < 0]; e = np.asarray(s.eye); ink = s.to_page(t[:, :2]); line = draw.bezier(c, 300)
            for _ in range(3):
                place, give = Guide.bend(s, ink); ink = s.to_page(t[:, :2] - (e[:, 0] + ink @ e[:, 1:].T) + place - t[:, 2:] * give)
            d = np.linalg.norm(ink[::4, None] - line[None], axis=2) * SIZE * 10; off.append(np.sqrt((d.min(1) ** 2).mean())); back.append(np.sqrt((d.min(0) ** 2).mean()))
        print(f"  through rig.py, {name}: ink off the line {np.mean(off):.2f} mm (worst line {max(off):.1f}), line off the ink {np.mean(back):.2f}; {stops} of {len(raws)} stopped"); first = np.mean(off) if num is None else first; ok &= stops == 0 and (num is None or np.mean(off) < first / 2)
    return ok


if __name__ == "__main__":
    {"tune": lambda: tune(float(sys.argv[2]) if len(sys.argv) > 2 else 60), "learn": lambda: learn(sys.argv[2]), "test": test}[sys.argv[1] if len(sys.argv) > 1 else "test"]()
