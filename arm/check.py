"""Dry-run checks: no arm, no camera. Each takes about a minute.

    $PY check.py sketch [from] [to]   # sketches of data/controlsketch/prep_catdog/strokes.npy, all 32 strokes each
    $PY check.py random               # 2000 of sim.random_strokes
    $PY check.py servo                # where the pen would really go, with this arm's measured lag and play
    $PY check.py rig                  # the code that drives the arm, against a pretend arm (stops included)
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import draw  # noqa: E402
import geom  # noqa: E402
from page import SIZE, Setup  # noqa: E402

SKETCH = HERE.parent / "data/controlsketch/prep_catdog/strokes.npy"


def random_strokes(n):
    sys.path.insert(0, str(HERE.parent))
    import torch
    from sim import random_strokes as rs
    return rs(n, gen=torch.Generator().manual_seed(0)).numpy()


def many(ctrls, name):
    s = Setup.load()
    draw.photo_pose(s)
    t0, st, why, exact, bad = time.time(), [], Counter(), [], 0
    turn = []
    for c in ctrls:
        try:
            tr = draw.plan(c, s)
        except draw.Refused as e:
            why[str(e).split(" by ")[0].split(":")[0]] += 1
            continue
        st.append(tr.stats)
        d = tr.phase == "draw"
        xy, h, _ = s.pen_at(tr.deg[d])
        exact.append(np.abs(np.c_[(xy - tr.want[d, :2]) * SIZE * 10, (h - tr.want[d, 2]) * 10]).max())
        # distance from the pen goals to the curve itself (not only to the timed points)
        lim = geom.LIM
        bad += int((tr.raw[:, :4] != np.clip(tr.raw[:, :4], 0, 4095)).any())
        m = np.minimum(tr.deg[:, :4] - lim[:, 0], lim[:, 1] - tr.deg[:, :4]).min()
        turn.append(m)
    e = np.concatenate([x["err_mm"] for x in st]); eh = np.concatenate([x["err_h_mm"] for x in st])
    sec, ds = np.array([x["seconds"] for x in st]), np.array([x["draw_seconds"] for x in st])
    q = lambda a, *p: " / ".join(f"{v:.2f}" for v in np.percentile(a, p))
    print(f"{name}: {len(st)} of {len(ctrls)} strokes planned in {time.time() - t0:.0f} s. Refused: {dict(why) or 'none'}")
    print(f"  arithmetic (joint angles before rounding): worst {max(exact):.4f} mm")
    print(f"  goals as motor units against the curve, sideways mm, median / 95% / worst: {q(e, 50, 95, 100)}; height: {q(eh, 50, 95, 100)}")
    print(f"  nearest any joint comes to a limit: {min(turn):.1f} deg (limits are 5 deg inside the stops); goals outside the motors' range: {bad}")
    print(f"  fastest joint while drawing: {max(x['draw_deg_s'] for x in st):.1f} deg/s, travelling: {max(x['travel_deg_s'] for x in st):.1f}")
    print(f"  lowest pen goal {min(x['lowest_cm'] for x in st) * 10:.1f} mm (floor {-draw.FLOOR * 10:.0f}), jaws never below {min(x['jaws_cm'] for x in st):.1f} cm")
    print(f"  seconds per stroke, 5% / median / 95%: {q(sec, 5, 50, 95)}, of which pen on paper {q(ds, 5, 50, 95)}; 32 strokes: {32 * sec.mean() / 60:.1f} min without photos")


# This arm's servos, from its own recordings (goal against measured angle in ~/so101/data/block_to_bin, hv_base and
# hv_pilot_base, 75,000 frames; see docs/notes_arm.md). Half the play in deg: (small, large) over the three sets.
PLAY = {"small": (0.16, 0.05, 0.05, 0.36), "large": (0.23, 0.95, 1.2, 0.47)}
LAG = 0.085             # s: 0.10-0.13 measured, less up to one 33 ms frame between reading and sending


def servo(goal, play, lag=LAG, rate=draw.RATE):
    """Joint goals -> joint angles: each trails its goal by `lag`, then stops `play` short of it from either side."""
    x, y, out = goal[0].copy(), goal[0].copy(), np.empty_like(goal)
    a = 1 - np.exp(-1 / rate / lag)
    play = np.array(play)
    for i, g in enumerate(goal):
        x = x + a * (g - x)
        y = np.clip(y, x - play, x + play)
        out[i] = y
    return out


def servo_check(n=600):
    s = Setup.load()
    c = np.load(SKETCH, allow_pickle=False).reshape(-1, 4, 2).astype(float)
    c = c[np.random.default_rng(0).choice(len(c), n, replace=False)]
    print(f"{n} real sketch strokes, pen path worked out from lag {LAG * 1000:.0f} ms and gear play; the paper itself is left out")
    for speed in (8.0, 12.0, 25.0):
        for size, play in PLAY.items():
            pos, high, bias, spread = [], [], [], []
            for k in c:
                tr = draw.plan(k, s, speed=speed)
                g = geom.unraw(tr.raw)
                q = g.copy(); q[:, :4] = servo(g[:, :4], play)
                d = tr.phase == "draw"
                xy, h, _ = s.pen_at(q[d])
                line = draw.bezier(k, 400) * SIZE * 10
                p = xy * SIZE * 10
                j = ((p[:, None] - line[None]) ** 2).sum(-1).argmin(1)
                e = p - line[j]
                pos.append(np.linalg.norm(e, axis=1)); high.append(h * 10 + draw.PRESS * 10)
                bias.append((p - tr.want[d, :2] * SIZE * 10).mean(0))
            pos, high = np.concatenate(pos), np.concatenate(high)
            print(f"  {speed:4.0f} mm/s, {size} play: off the line by {np.median(pos):.2f} mm median, {np.percentile(pos, 95):.2f} at 95%;  "
                  f"height off by {np.percentile(high, 2):+.1f} to {np.percentile(high, 98):+.1f} mm;  "
                  f"more than {draw.PRESS * 10:.0f} mm too high (no ink) {100 * (high > draw.PRESS * 10).mean():.0f}% of the time")


# -- a pretend arm, so that rig.py's stops can be tried
class Clock:
    """Time that only passes when somebody sleeps."""
    def __init__(self):
        self.t, self.tick = 0.0, None

    def perf_counter(self):
        return self.t

    def sleep(self, dt):
        self.t += max(dt, 0)
        if self.tick:
            self.tick(max(dt, 0))


class PretendBus:
    """Servos that trail, have play and sag; paper at a tilted height; a pen that gives a little.
    `pen_really` may differ from setup.json, as a badly measured marker would."""
    def __init__(self, clock, s, start, sag=(0.0, 1.8, 2.0, 0.0), paper=(-0.25, 0.1, -0.15), pen_really=None):
        self.c, self.s, self.sagdeg, self.paper = clock, s, np.array(sag), paper
        self.pen = pen_really or s.pen
        self.goal = {j: int(v) for j, v in zip(geom.kin.ARM, start)} | {"gripper": 1320}
        self.x = geom.unraw(start)[:4].astype(float); self.y = self.x.copy()
        self.box = None          # (page x0, y0, x1, y1, height cm): something in the way
        self.stuck, self.writes, self.touching, self.deepest = None, [], False, 9.0
        clock.tick = self.step

    def g5(self):
        return np.array([self.goal[j] for j in geom.kin.ARM])

    def step(self, dt):
        n = max(1, int(dt / 0.01))
        g = geom.unraw(self.g5())[:4]
        for _ in range(n):
            self.x = self.x + (1 - np.exp(-dt / n / LAG)) * (g - self.x)
            y = np.clip(self.y, self.x - PLAY["small"], self.x + PLAY["small"])
            if self.stuck is not None:
                y[self.stuck] = self.y[self.stuck]
            self.y = y

    def tip(self):
        q = np.r_[self.y + self.sagdeg, geom.ROLL]
        return geom.pen_tip(q[None], self.pen)[0][0]

    def ground(self, tip):
        x, y = self.s.to_page(tip[:2])
        z = self.paper[0] + self.paper[1] * x + self.paper[2] * y
        b = self.box
        return b[4] if b and b[0] < x < b[2] and b[1] < y < b[3] else z

    def sync_write(self, what, vals, normalize=False, num_retry=0):
        assert what == "Goal_Position", what
        self.goal.update(vals); self.writes.append((self.c.t, dict(self.goal)))

    def sync_read(self, what, joints=None, normalize=False, num_retry=0):
        tip = self.tip(); deep = self.ground(tip) - tip[2]
        self.touching = deep > 0; self.deepest = min(self.deepest, -deep)
        q = np.r_[self.y + self.sagdeg, geom.ROLL]
        if what == "Present_Position":
            return {j: int(v) for j, v in zip(geom.kin.ARM, geom.raw(q))} | {"gripper": 1320}
        if what == "Present_Load":     # 3 % a millimetre beyond the first 5 mm: 4 mm did not show on 21 Dec
            l = 300 * max(deep - 0.5, 0)
            return {j: int(v) for j, v in zip(geom.kin.ARM, (0, 50 - l, 40 + l, 10, 0))} | {"gripper": 90}
        if what == "Present_Temperature":
            return {j: 40 for j in geom.kin.JOINTS}
        if what == "Torque_Enable":
            return {j: 1 for j in geom.kin.JOINTS}
        if what == "Goal_Position":
            return dict(self.goal)
        raise AssertionError(what)


def rig_check():
    import copy
    import tempfile
    import page
    import rig as R
    REAL = Setup.load()
    page.SETUP = Path(tempfile.mkdtemp()) / "setup.json"       # from here on: never the real one
    m = R.gd_arm()

    def fresh(**kw):
        s = Setup(fwd=REAL.fwd, tilt=REAL.tilt, lean=REAL.lean, pen=list(REAL.pen), pen_measured="pretend")
        clock = Clock()
        arm = m.Arm.__new__(m.Arm)
        arm.bus = PretendBus(clock, s, geom.raw(draw.photo_pose(s)[None])[0], **kw); arm.goal = dict(arm.bus.goal)
        m.time = clock; clock.time = time.time; clock.strftime = time.strftime
        r = R.Rig(arm, s, clock); r.arm.start()
        return r, arm.bus

    def person(bus):
        """Presses Enter until the tip is on the paper, then t."""
        def ask(_):
            bus.sync_read("Present_Position")
            return "t" if bus.touching else ""
        return ask

    quiet = lambda *a, **k: None
    ok = lambda name, good, more="": print(f"  {'pass' if good else 'FAIL'}  {name}  {more}")

    # 1. air, before anything is measured
    r, b = fresh()
    for c in draw.scribbles(3):
        r.stroke(draw.plan(c, r.s, "air"))
    hs = [r.height([w[1][j] for j in geom.kin.ARM]) for w in b.writes]
    ok("air: three strokes", min(hs) >= draw.AIR_FLOOR, f"lowest goal {min(hs) * 10:.0f} mm above the paper; pretend pen really came to {b.deepest * 10:.0f} mm")

    # 2. touch, with the marker sticking out 4 mm less than the ruler said
    r, b = fresh(pen_really=[REAL.pen[0] - 0.4, 0, 0])
    off = r.touch(person(b), say=quiet)
    ok("touch: five points", off < 0.1 and b.deepest > -0.25, f"plane within {off * 10:.2f} mm, deepest press {-b.deepest * 10:.1f} mm, goal height at the page's middle {r.s.plane(np.array([.5, .5])) * 10:.1f} mm")

    # 3. paper with those heights: is the pen on the paper for the whole of every stroke, and off it otherwise?
    b.deepest = 9; on = {"draw": [], "travel": []}
    old = r.follow

    def spy(raw, phase, floor, watch=True):
        ends = []
        real = r.send

        def send(g, f):
            real(g, f); tip = b.tip(); ends.append(b.ground(tip) - tip[2])
        r.send = send
        try:
            old(raw, phase, floor, watch)
        finally:
            r.send = real
        e, p = np.array(ends), np.array(phase)
        on["draw"].append(e[p == "draw"]); on["travel"].append(e[(p == "in") | (p == "out") | (p == "across")])
    r.follow = spy
    for c in np.concatenate([draw.circle(), draw.square(), draw.scribbles(6)]):
        r.stroke(draw.plan(c, r.s, "paper"))
    d, t = np.concatenate(on["draw"]) * 10, np.concatenate(on["travel"]) * 10
    ok("paper: 14 strokes", (d > 0).mean() > 0.99 and t.max() < -5, f"pressed {np.percentile(d, 1):.1f} to {np.percentile(d, 99):.1f} mm deep while drawing; {-t.max():.0f} mm clear on the way")
    r.follow = old

    # 4. a goal below the floor is never sent
    tr = draw.plan(draw.scribbles(1)[0], r.s, "paper")
    bad = copy.deepcopy(tr); k = int(np.where(bad.phase == "draw")[0][5])
    q, _ = r.s.joints(bad.want[k, :2], -1.0); bad.raw[k] = geom.raw(q)[0]
    n0 = len(b.writes); res = R.guarded(r, lambda: r.stroke(bad))
    hs = [r.height([w[1][j] for j in geom.kin.ARM]) for w in b.writes[n0:]]
    ok("floor: a goal 10 mm too deep", res == "stopped" and min(hs) >= -draw.FLOOR, f"lowest goal sent {min(hs) * 10:.1f} mm, left {hs[-1] * 10:.0f} mm up")

    # 5. a 25 mm box on the page
    n0 = len(b.writes); r.goto(draw.photo_pose(r.s), "back"); b.box = (0, 0, 1, 1, 2.0); b.deepest = 9
    res = R.guarded(r, lambda: r.stroke(tr))
    ok("load stop: something 20 mm high on the page", res == "stopped", f"pushed {-b.deepest * 10:.0f} mm into it before stopping")
    b.box = None

    # 6. Ctrl+C in the middle of a line
    r.goto(draw.photo_pose(r.s), "back"); hook = r.hook

    def ctrl_c(phase, loads, base):
        if phase == "draw":
            raise KeyboardInterrupt
    r.hook = ctrl_c; res = R.guarded(r, lambda: r.stroke(tr)); r.hook = hook
    h = r.height(r.goal5()); ok("Ctrl+C while drawing", res == "stopped" and h > 1.5, f"pen goal left {h * 10:.0f} mm above the paper")

    # 7. a joint that does not move
    r.goto(draw.photo_pose(r.s), "back"); b.stuck = 1
    res = R.guarded(r, lambda: r.stroke(tr)); ok("blocked shoulder", res == "stopped"); b.stuck = None

    # 8. paper heights missing; marker longer than measured by 1 cm; the marker not reaching the paper
    r, b = fresh(); ok("paper refused without a touch", R.guarded(r, lambda: r.stroke(draw.plan(draw.scribbles(1)[0], r.s, "paper"))) == "stopped")
    r, b = fresh(pen_really=[REAL.pen[0] - 1.5, 0, 0]); res = R.guarded(r, lambda: r.touch(person(b), say=quiet))
    ok("marker 15 mm shorter than measured", res == "stopped", "stops at the floor instead of going on down")
    r, b = fresh(pen_really=[REAL.pen[0] + 1.0, 0, 0]); r.touch(person(b), say=quiet)
    ok("marker 10 mm longer than measured", b.deepest > -0.3, f"deepest press {-b.deepest * 10:.1f} mm")
    # 9. the way from the handoff pose, and pointing at the crosses
    r, b = fresh(); f, l, h, p = m.HANDOFF
    r.goto(np.r_[geom.kin.solve(f, l, h, p), geom.ROLL], "handoff"); r.goto(draw.photo_pose(r.s), "back")
    for name in ("P1", "P2"):
        R.point(r, name)
        from photo import CROSSES
        miss = b.tip()[:2] - r.s.to_table(np.array(CROSSES[name]) / 120 + 0.5)
        ok(f"point {name}", np.abs(miss).max() < 0.3, f"tip {np.abs(miss).max() * 10:.1f} mm off, {(b.tip()[2] - b.ground(b.tip())) * 10:.0f} mm above the paper")
        r.up(1.5)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "random"
    if what == "sketch":
        a, b = (int(v) for v in (sys.argv[2:4] or (0, 100)))
        many(np.load(SKETCH, allow_pickle=False)[a:b].reshape(-1, 4, 2).astype(float), f"sketches {a}-{b}")
    elif what == "random":
        many(random_strokes(2000).astype(float), "sim.random_strokes")
    elif what == "servo":
        servo_check()
    elif what == "rig":
        rig_check()
