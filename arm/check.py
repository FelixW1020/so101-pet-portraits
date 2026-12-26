"""Dry-run checks: no arm, no camera. Each takes about a minute.

    $PY check.py sketch [from] [to]   # sketches of data/controlsketch/prep_catdog/strokes.npy, all 32 strokes each
    $PY check.py random               # 2000 of sim.random_strokes
    $PY check.py servo                # where the pen would really go, with this arm's measured lag and play
    $PY check.py rig                  # the code that drives the arm, against a pretend arm (stops included)
    $PY check.py ipad                 # a pretend iPad, moved and turned: does the arm find it by touching it?
    $PY check.py ipad recorded [hard] [at=0]  # the same with the arm hanging as it did in old recordings; hard: glass that does not give
    $PY check.py ipad faults [healthy]  # it locks, slides, reports twice, or a finger touches it: does the arm stop in time?
    $PY check.py faults               # the same when readings, the connection, the loop or the person go wrong
    $PY check.py brush                # brush strokes on paper: planned height, floor, taper, the session's 96 strokes
    $PY check.py log out/RUN          # a real run: pressure and place as the encoders saw them, against the plan
    $PY check.py height [sheets]      # sheets of the brush session on the pretend arm: how well the pressure is kept
"""
from __future__ import annotations

import json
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
    def __init__(self, clock, s, start, sag=(0.0, 1.8, 2.0, 0.0), paper=(-0.25, 0.1, -0.15), pen_really=None, play=PLAY["small"], stick=1.0):
        self.c, self.s, self.sagdeg, self.paper = clock, s, np.array(sag), paper
        self.pen = pen_really or s.pen
        self.play, self.stick, self.moving = np.array(play), stick, np.zeros(4, bool)     # stick: times the play before it starts to move
        self.goal = {j: int(v) for j, v in zip(geom.kin.ARM, start)} | {"gripper": 1320}
        self.x = geom.unraw(start)[:4].astype(float); self.y = self.x.copy()
        self.box = None          # (page x0, y0, x1, y1, height cm): something in the way
        self.hard = False        # True: the pen stops at the paper or box instead of pressing in
        self.push = 0.0          # hard: mm the motors aimed past it, at most
        self.stuck, self.writes, self.touching, self.deepest = None, [], False, 9.0
        clock.tick = self.step

    def g5(self):
        return np.array([self.goal[j] for j in geom.kin.ARM])

    def step(self, dt):
        n = max(1, int(dt / 0.01))
        g = geom.unraw(self.g5())[:4]
        for _ in range(n):
            self.x = self.x + (1 - np.exp(-dt / n / LAG)) * (g - self.x)
            off = np.abs(self.x - self.y)
            self.moving = np.where(self.moving, off > self.play * 0.999, off > self.play * self.stick)
            y = np.where(self.moving, np.clip(self.y, self.x - self.play, self.x + self.play), self.y)
            if self.stuck is not None:
                y[self.stuck] = self.y[self.stuck]
            self.y = y                                         # first: how the arm hangs may depend on it
            if self.hard:
                t = self.tip(); self.push = max(self.push, (self.ground(t) - t[2]) * 10)      # play taken up, glass away: how far would it go?
                if t[2] < self.ground(t) - 0.005:              # it stands 0.05 mm in, so that a touch is noticed
                    lo, hi = 0.0, 10.0
                    for _ in range(14):
                        m = (lo + hi) / 2; self.y = y - [0, m, 0, 0]; t = self.tip()
                        lo, hi = (m, hi) if t[2] < self.ground(t) - 0.005 else (lo, m)
                    self.y = y - [0, lo, 0, 0]

    def tip(self, y=None):
        q = np.r_[(self.y if y is None else y) + self.sagdeg, geom.ROLL]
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
            if self.hard:                # how far the motors would go on without the obstacle
                t = self.tip(self.x); deep = self.ground(t) - t[2]
            l = 300 * max(deep - 0.5, 0)
            return {j: int(v) for j, v in zip(geom.kin.ARM, (0, 50 - l, 40 + l, 10, 0))} | {"gripper": 90}
        if what == "Present_Temperature":
            return {j: 40 for j in geom.kin.JOINTS}
        if what == "Torque_Enable":
            return {j: 1 for j in geom.kin.JOINTS}
        if what == "Goal_Position":
            return dict(self.goal)
        raise AssertionError(what)


class RecordedBus(PretendBus):
    """Hangs as this arm did in the hv_base and hv_pilot_base recordings (measured minus goal, medians by reach of the
    jaws, worked out by the second session): the elbow 0.5 deg near, 3.5 deg far. Other poses than drawing's, no proof."""
    @property
    def sagdeg(self):
        if not hasattr(self, "y"):
            return np.zeros(4)
        t = geom.pen_tip(np.r_[self.y, geom.ROLL][None], (0, 0, 0))[0][0]
        return np.array([0, 0.5, np.interp(np.hypot(t[0], t[1]), (15, 19, 23, 27, 31.5), (0, 0.5, 2.4, 2.7, 3.55)), 0])
    @sagdeg.setter
    def sagdeg(self, v):
        pass


class GrowingBus(PretendBus):
    """Hangs in proportion to its reach: sag as given at 22 cm, 1.4 times that at the page's far edge."""
    @property
    def sagdeg(self):
        return self._s * (np.clip(geom.pen_tip(np.r_[self.y, geom.ROLL][None], self.pen)[0][0][0] / 22, 0.4, 1.7) if hasattr(self, "y") else 1.0)
    @sagdeg.setter
    def sagdeg(self, v):
        self._s = v


def pretend():
    """-> rig module, the real setup, fresh(...) that makes a Rig on a pretend arm, person(bus) who types for `touch`."""
    import tempfile
    import page
    import rig as R
    REAL = Setup.load()
    page.SETUP = Path(tempfile.mkdtemp()) / "setup.json"       # from here on: never the real one
    m = R.gd_arm()

    def fresh(soft=0.0, bus=PretendBus, **kw):
        s = Setup(fwd=REAL.fwd, tilt=REAL.tilt, lean=REAL.lean, pen=list(REAL.pen), pen_measured="2026-01-01 00:00", soft=soft, deep=REAL.deep)
        clock = Clock()
        arm = m.Arm.__new__(m.Arm)
        arm.bus = bus(clock, s, geom.raw(draw.photo_pose(s)[None])[0], **kw); arm.goal = dict(arm.bus.goal)
        m.time = clock; clock.time = time.time; clock.strftime = time.strftime
        r = R.Rig(arm, s, clock); r.arm.start(); r.m = m
        return r, arm.bus

    def person(bus):
        """Presses Enter until the tip is on the paper, then t."""
        def ask(_):
            bus.sync_read("Present_Position")
            return "t" if bus.touching else ""
        return ask
    return R, REAL, fresh, person


def rig_check():
    import copy
    R, REAL, fresh, person = pretend()
    m = R.gd_arm()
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

    def spy(raw, phase, floor, watch=True, tr=None):
        ends = []
        real = r.send

        def send(g, f):
            real(g, f); tip = b.tip(); ends.append(b.ground(tip) - tip[2])
        r.send = send
        try:
            old(raw, phase, floor, watch, tr)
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
    # brush: the wrong tool, a brush seen too deep, and air mode after the touch (what the first session measures)
    r, b = fresh(); r.touch(person(b), say=quiet); one = draw.prime()[0]
    ok("brush stroke refused with a marker in the jaws", R.guarded(r, lambda: r.stroke(draw.plan(one, r.s))) == "stopped")
    r, b = fresh(soft=1.5); r.touch(person(b), say=quiet); r.s.paper_m[0] += 0.4; r.hold = False; b.deepest = 9
    ok("brush seen 4 mm too deep", R.guarded(r, lambda: r.stroke(draw.plan(one, r.s))) == "stopped", f"stopped {-b.deepest * 10:.1f} mm deep")
    r, b = fresh(soft=1.5); r.touch(person(b), say=quiet); tr = draw.plan(one, r.s, "air"); r.goto(tr.deg[0], "back"); b.deepest = 9; r.stroke(tr)
    p, seen = R.along(one, tr, r.rows, r.s)
    ok("air: a brush stroke 3 cm up, steered and measured", b.deepest > 2.4 and np.abs(seen - p)[1:-1, 2].max() < 0.5, f"height off by {np.sqrt(((seen - p)[:, 2] ** 2).mean()) * 3:.2f} mm rms, lowest {b.deepest * 10:.0f} mm above the paper")
    # prompts: stop between sheets, and the ladder and priming strokes, which have no sheets
    import tempfile
    for what, n in (("session/brush.npy", 12), ("ladder", 10), ("prime", 3)):
        r, b = fresh(soft=1.5); r.touch(person(b), say=quiet); asked = []
        c, info, extra = draw.load(str(HERE / what) if "/" in what else what)
        book = R.Book(Path(tempfile.mkdtemp()), r.s, extra); some = slice(0, 14)

        def answer(t):
            asked.append(t); return "stop" if t.startswith("SHEET 2") else ""
        res = R.guarded(r, lambda: R.session(r, [draw.plan(k, r.s) for k in c[some]], c[some], info[some], extra, book, ask=answer, say=quiet))
        ok(f"session on {what}", res is None and len(book.strokes) == n, f"{n} strokes; asked: " + " / ".join(asked))
    # 9. the way from the handoff pose, and pointing at the crosses
    r, b = fresh(); f, l, h, p = m.HANDOFF
    r.goto(np.r_[geom.kin.solve(f, l, h, p), geom.ROLL], "handoff"); r.goto(draw.photo_pose(r.s), "back")
    r.goto(np.r_[geom.kin.solve(f, l, h, p), geom.ROLL], "handoff"); n = len(r.rows); r.goto(np.array(R.UPRIGHT), "upright"); tip = geom.pen_tip(np.array([x[3] for x in r.rows[n:]]), r.s.pen)[0]
    ok("upright with the marker in", tip[:, 2].min() > 14 and tip[-1, 2] > 40 and tip[:, 0].min() > 0, f"tip never under {tip[:, 2].min():.0f} cm, ends {tip[-1, 2]:.0f} cm up, {tip[-1, 0]:.0f} cm in front of the base")
    import copy as _c
    r2, b2 = fresh(); why = R.guarded(r2, lambda: R.fold(r2), lift=False); ok("no folding from elsewhere", why == "stopped", "")
    jaws = r.arm.goal["gripper"]; off = []; b.disable_torque = lambda *x, **k: off.append(1); n = len(r.rows); R.fold(r); tip = geom.pen_tip(np.array([x[3] for x in r.rows[n:]]), r.s.pen)[0]
    ok("folding, then the motors off", off == [1] and r.arm.goal["gripper"] == jaws and tip[:, 2].min() > 35 and tip[:, 0].min() > -5 and geom.unraw(r.goal5())[2] > 88, f"tip never under {tip[:, 2].min():.0f} cm, at most {-tip[:, 0].min():.0f} cm behind the base, elbow {geom.unraw(r.goal5())[2]:.0f} deg; jaws untouched")
    r, b = fresh(); r.goto(np.array(R.UPRIGHT), "upright"); r.goto(draw.photo_pose(r.s), "back")
    for name in ("P1", "P2"):
        R.point(r, name)
        from photo import CROSSES
        miss = b.tip()[:2] - r.s.to_table(np.array(CROSSES[name]) / 120 + 0.5)
        ok(f"point {name}", np.abs(miss).max() < 0.3, f"tip {np.abs(miss).max() * 10:.1f} mm off, {(b.tip()[2] - b.ground(b.tip())) * 10:.0f} mm above the paper")
        r.up(1.5)


def fault_check():
    """Every fault the second session found on 23 Dec, and some more. `main` runs the real commands."""
    import contextlib
    import io
    import os
    import signal
    import page
    R, REAL, fresh, person = pretend()
    ok = lambda name, good, more="": print(f"  {'pass' if good else 'FAIL'}  {name}  {more}")
    line = draw.line((.2, .3), (.8, .7))[:, :2]
    mm = lambda r, b: (b.tip()[2] - b.ground(b.tip())) * 10

    def quiet(f):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            res = f()
        return res, " ".join(out.getvalue().split())

    def ready(soft=0.0, **kw):
        r, b = fresh(soft=soft, **kw); r.touch(person(b), say=lambda *a: None); r.goto(draw.photo_pose(r.s), "back"); b.deepest = 9
        return r, b

    def run(r, b, tr, broken=None, frac=0.5, phase="draw"):
        """Draw `tr`; `broken(what, value, seconds since the fault began)` alters each reading from then on."""
        k = np.where(tr.phase == phase)[0]; at = r.clock.t + k[int(len(k) * frac)] / draw.RATE; real = b.sync_read; n0 = len(b.writes)

        def read(what, *a, **kw):
            x = real(what, *a, **kw); t = r.clock.t - at
            return broken(what, x, t) if broken and t > 0 else x
        b.sync_read = read
        try:
            res, out = quiet(lambda: R.guarded(r, lambda: r.stroke(tr)))
        finally:
            b.sync_read = real
        w = b.writes[n0:]; g = np.array([[x[1][j] for j in geom.kin.ARM] for x in w]); t = np.array([x[0] for x in w])
        r.clock.sleep(1.0)
        return res, out, np.abs(np.diff(g, axis=0)).max() / geom.kin.K, min(r.height(x) for x in g) * 10, t, g

    # 1. wrong positions
    r, b = ready(); base = run(r, b, draw.plan(line, r.s)); worst, low, res = 0, 9, []
    for j in range(4):
        for deg in (15, 45, -45):
            r, b = ready(); done = []

            def once(what, x, t):
                if what == "Present_Position" and not done:
                    done.append(1); x[geom.kin.ARM[j]] += int(deg * geom.kin.K)
                return x
            x = run(r, b, draw.plan(line, r.s), once); res.append(x[0]); worst, low = max(worst, x[2]), min(low, x[3])
    ok("one wrong position, 12 kinds", all(v != "stopped" for v in res) and worst < 3 and low >= base[3] - 0.1, f"carried on; largest goal step {worst:.1f} deg (without fault {base[2]:.1f}), lowest goal {low:.1f} mm ({base[3]:.1f})")
    ends, low = [], 9
    for j in range(4):
        for deg in (15, -15, 45):
            r, b = ready()

            def always(what, x, t):
                if what == "Present_Position":
                    x[geom.kin.ARM[j]] += int(deg * geom.kin.K)
                return x
            x = run(r, b, draw.plan(line, r.s), always); ends.append((x[0], mm(r, b), x[2])); low = min(low, x[3])
    ok("a position that stays wrong, 12 kinds", all(e[0] == "stopped" and e[1] > 5 and e[2] < 17 for e in ends) and low >= -draw.FLOOR * 10, f"stopped; pen {min(e[1] for e in ends):.0f} to {max(e[1] for e in ends):.0f} mm up, largest goal step {max(e[2] for e in ends):.0f} deg, lowest goal {low:.1f} mm")
    r, b = ready(1.5, play=GUESSES["elbow 1"], stick=1.3); one = draw.plan(draw.prime()[0], r.s); ref = run(r, b, one)[5]; far = 0
    tips = lambda g: geom.pen_tip(np.c_[geom.unraw(g)[:, :4], np.full(len(g), geom.ROLL)], r.s.pen)[0]
    for j in range(4):
        for deg in (3, -6, 9):
            r, b = ready(1.5, play=GUESSES["elbow 1"], stick=1.3); done = []

            def small(what, x, t):
                if what == "Present_Position" and not done:
                    done.append(1); x[geom.kin.ARM[j]] += int(deg * geom.kin.K)
                return x
            g = run(r, b, one, small)[5]; n = min(len(g), len(ref)); far = max(far, np.linalg.norm(tips(g[:n]) - tips(ref[:n]), axis=1).max() * 10)
    ok("one slightly wrong position while brushing, 12 kinds", far < 1.0, f"moves the brush's goal by at most {far:.1f} mm")

    # 2. the connection
    for soft, name in ((0.0, "marker"), (1.5, "brush")):
        r, b = ready(soft); tr = draw.plan(draw.prime()[0] if soft else line, r.s)

        def lost(what, x, t):
            if t < 0.3:
                raise ConnectionError("Failed to sync read")
            return x
        x = run(r, b, tr, lost); ok(f"no answer for 0.3 s, {name}", x[0] == "stopped" and mm(r, b) > 10 and "Pen lifted" in x[1], f"pen {mm(r, b):.0f} mm up")
    r, b = ready(); tr = draw.plan(line, r.s); write = b.sync_write

    def dead(what, x, t):
        def nothing(*a, **k):
            raise ConnectionError("no port")
        b.sync_write = nothing
        raise ConnectionError("no port")
    x = run(r, b, tr, dead); b.sync_write = write
    ok("connection gone for good", x[0] == "stopped" and "MAY STILL BE ON THE PAPER" in x[1], "says so: " + x[1][-110:])

    # 3. Ctrl+C twice, as real signals; an error in the program
    r, b = ready(); tr = draw.plan(line, r.s); hook, send, first = r.hook, r.send, []

    def press(phase, l, base):
        if phase == "draw":
            first.append(r.clock.t); os.kill(os.getpid(), signal.SIGINT)

    def again(g, f, tries=0):
        if first and r.clock.t - first[0] > 0.15 and len(first) < 4:
            first.append(0); os.kill(os.getpid(), signal.SIGINT)
        return send(g, f, tries)
    r.hook, r.send = press, again; x = run(r, b, tr)
    ok("Ctrl+C four times", x[0] == "stopped" and len(first) == 4 and mm(r, b) > 10, f"pen {mm(r, b):.0f} mm up")
    r, b = ready(); r.hook = lambda *a: 1 / 0 if a[0] == "draw" else None; x = run(r, b, draw.plan(line, r.s))
    ok("an error in the program", x[0] == "stopped" and "ZeroDivisionError" in x[1] and mm(r, b) > 10, f"pen {mm(r, b):.0f} mm up, and the error is shown")

    # 4. the loop stalls: no hurrying afterwards
    fast = []
    for ph, sec in (("draw", 0.5), ("draw", 2.0), ("down", 1.0), ("in", 1.0), ("out", 1.0)):
        r, b = ready(); done = []

        def stall(what, x, t):
            if not done:
                done.append(1); r.clock.sleep(sec)
            r.clock.t += 0.002
            return x
        x = run(r, b, draw.plan(line, r.s), stall, 0.3, ph); t, g = x[4], x[5]
        v = [np.abs(g[k + 5] - g[k]).max() / geom.kin.K / max(t[k + 5] - t[k], 0.1) for k in range(len(g) - 5)]
        fast.append((x[0] != "stopped", max(v)))
    ok("the loop stalls 0.5 to 2 s", all(a for a, _ in fast) and max(v for _, v in fast) < draw.TRAVEL_DEG_S * 1.1, f"goes on at up to {max(v for _, v in fast):.0f} deg/s (limit {draw.TRAVEL_DEG_S:.0f})")
    off = []
    for ph in ("none", "in", "down", "draw", "out"):       # is the time between two strokes the real one, with a pause in the first?
        r, b = ready(); tr = draw.plan(line, r.s); inked = []; tick = b.step

        def ink(dt):
            tick(dt); t = b.tip(); inked.append((r.clock.t, t[2] < b.ground(t)))
        r.clock.tick = ink; done = []

        def stall(what, x, t):
            if not done:
                done.append(1); r.clock.sleep(1.0)
            return x
        run(r, b, tr, stall if ph != "none" else None, 0.3, ph if ph != "none" else "draw")
        _, since = r.stroke(tr); t = np.array(inked); on = np.where(np.diff(t[:, 1]) != 0)[0]
        off.append(since - (t[on[2], 0] - t[on[1], 0]))
    ok("the time since the last stroke, after a 1 s pause anywhere", max(np.abs(np.array(off) - off[0])) < 0.05, f"the same as without a pause to {max(np.abs(np.array(off) - off[0])):.2f} s ({off[0]:.2f} s more than from ink to ink: a marker touches before its line begins)")
    r, b = ready(); n0 = len(b.writes)
    try:
        r.send(r.goal5() + [600, 0, 0, 0, 0], -draw.FLOOR); far = True
    except R.Stop:
        far = False
    ok("a goal 53 deg away in one step", not far and len(b.writes) == n0, "refused")

    # 5. something hard on the page
    push = []
    for box, tr_of in ((2.0, line), (1.0, line)):
        r, b = ready(); tr = draw.plan(tr_of, r.s); b.box = (0, 0, 1, 1, box); b.hard = True; deep, tick = [0], b.step

        def step(dt):
            tick(dt); g = geom.pen_tip(np.r_[b.x + b.sagdeg, geom.ROLL][None], b.pen)[0][0]; deep[0] = max(deep[0], box - g[2])
        r.clock.tick = step
        x = run(r, b, tr); push.append((x[0], deep[0] * 10, x[1][:75]))
    ok("a hard thing 20 or 10 mm high under the pen", all(p[0] == "stopped" and p[1] < 14 for p in push), "; ".join(f"motors aimed {p[1]:.0f} mm into it, {p[2]}" for p in push))

    # 6. the commands themselves
    def main(r, *argv, inputs=()):
        import builtins
        said, real = list(inputs), (R.connect, builtins.input, sys.argv)
        r.s.save(); R.connect = lambda s, look_only=False: (setattr(r, "s", s), (r.m, r))[1]; builtins.input = lambda *_: said.pop(0); sys.argv = ["rig.py", *argv, "--i-may-move-the-arm"]
        r.arm.bus.disconnect = lambda **k: None; n0 = len(r.arm.bus.writes)
        try:
            _, out = quiet(R.main)
        finally:
            R.connect, builtins.input, sys.argv = real
        return out, [[w[1][j] for j in geom.kin.ARM] for w in r.arm.bus.writes[n0:]]
    r, b = ready(); grip = type(r.arm).grip_until_contact
    type(r.arm).grip_until_contact = lambda self, n: (1300, 1270)
    main(r, "grip"); s = Setup(**json.loads(page.SETUP.read_text()))
    ok("grip forgets the pen's length and the paper's height, on disk", s.pen_measured == "" and s.paper_measured == "" and s.paper_z == [0.0] * 3)
    r.goto(draw.photo_pose(r.s), "back"); res, out = quiet(lambda: R.guarded(r, lambda: r.stroke(draw.plan(line, r.s))))
    ok("no stroke on paper after a new grip", res == "stopped" and "not measured" in out)

    def nothing(self, n):
        raise RuntimeError("the jaws closed all the way without meeting anything")
    type(r.arm).grip_until_contact = nothing
    r, b = ready(); out, w = main(r, "grip"); type(r.arm).grip_until_contact = grip
    ok("a failed grip does not move the arm", "STOPPED" in out and not w, f"{len(w)} goals written")
    r, b = ready(); out, w = main(r, "park", inputs=["no"]); ok("park answered with no does not move the arm", "STOPPED" in out and not w)
    r, b = ready(); hits = []

    def folding(self):
        b.sync_write("Goal_Position", dict(self.goal)); hits.append(len(b.writes)); os.kill(os.getpid(), signal.SIGINT)
    park = type(r.arm).park; type(r.arm).park = folding; out, w = main(r, "park", inputs=["yes"]); type(r.arm).park = park
    ok("Ctrl+C while folding: holds, sends nothing more", "STOPPED" in out and len(w) == 1 and "lifted" not in out)
    P = sys.modules["so101_core.park"]; sleep, fold, step = P.time, P.park, []
    try:
        for deg in (0, 45, -45):
            r, b = ready(); real, armed = b.sync_read, []

            def once(what, *a, **k):
                x = real(what, *a, **k)
                if what == "Present_Position" and armed == [1]:
                    armed.append(2); x["shoulder_lift"] += int(deg * geom.kin.K)
                return x
            b.enable_torque = b.disable_torque = lambda *a, **k: None; b.sync_read = once; P.time = r.clock
            P.park = lambda *a, **k: (armed.append(1), fold(*a, **k))         # wrong exactly where the shared code reads its start
            n0 = len(b.writes); quiet(lambda: r.arm.park()); g = np.array([[w[1][j] for j in geom.kin.ARM] for w in b.writes[n0 - 1:]])
            step.append((np.abs(np.diff(g, axis=0)).max() / geom.kin.K, armed == [1, 2]))
    finally:
        P.time, P.park = sleep, fold
    ok("one wrong position while folding", all(a for _, a in step) and max(v for v, _ in step) < step[0][0] + 0.2, f"largest goal step {max(v for v, _ in step):.1f} deg (without fault {step[0][0]:.1f})")
    kept = []
    for soft in (0.0, 1.5):
        r, b = fresh(soft=soft, sag=(0.0, 1.8, 3.5, 0.0)); res, out = quiet(lambda: R.guarded(r, lambda: r.touch(person(b)))); kept.append((res != "stopped", out[-60:]))
    ok("touch accepts an arm whose elbow hangs 3.5 deg", all(k for k, _ in kept), "" if all(k for k, _ in kept) else str(kept))
    r, b = ready(); r.s.save(); quiet(lambda: R.guarded(r, lambda: r.touch(lambda _: "q"))); s = Setup(**json.loads(page.SETUP.read_text()))
    ok("a touch that is broken off voids the old heights on disk", s.paper_measured == "")


def ipad_check():
    import contextlib
    import copy
    import io
    import ipad
    R, REAL, fresh, person = pretend()
    ok = lambda name, good, more="": print(f"  {'pass' if good else 'FAIL'}  {name}  {more}")

    class PretendScreen(ipad.Screen):
        """A glass plate somewhere that notes where the pretend pen touches it, behind a pretend server.py: everything
        above _get is the real code. gone_after: it locks at that tap, before reporting it (for gone_for s). twice: s after which every
        tap is reported again. deaf: from this tap on the page is awake but does not feel the pen. slide: cm it slides away from the arm at the third tap."""
        def __init__(self, r, b, really, gone_after=None, twice=None, slide=0.0, gone_for=1e9, resized=None, deaf=99):
            self.r, self.log, self.live, self.n, self.gone, self.taps, self.again = r, [], None, 0, None, 0, []
            tick, self.held, self.size_now = b.step, [], [1180, 820]

            def step(dt):
                tick(dt); t = b.tip(); x, y = map(float, really.to_page(t[:2])); now = r.clock.t
                if self.gone is not None and now > self.gone + gone_for:       # back again: the page sends what it had kept
                    self.gone = None
                    for e in self.held:
                        self.put(**e)
                while self.again and self.again[0][0] < now:
                    self.put(type="down", **self.again.pop(0)[1])
                if t[2] <= b.ground(t):
                    if self.live is None:
                        self.live = []; self.taps += 1
                        if self.taps == gone_after:
                            self.gone = now
                        if self.taps < deaf:
                            self.put(type="down", x=x, y=y)
                        if twice:
                            self.again.append((now + twice, dict(x=x, y=y)))
                        if self.taps == resized:
                            self.size_now = [1180, 746]
                        if slide and self.taps == 3:
                            really.fwd += slide
                    self.live.append([x, y, np.nan, 1.2, now * 1000])
                elif self.live is not None:
                    self.put(type="stroke", clear=self.n, points=self.live); self.live = None
            r.clock.tick = step
            super().__init__(); self.sleep = r.clock.sleep

        def put(self, **e):
            if self.gone is None:
                self.log.append(dict(e, n=len(self.log)))
            else:
                self.held.append(e)

        def _get(self, path, body=None):
            if path == "/pads":
                return [dict(page="p", age_ms=0 if self.gone is None else (self.r.clock.t - self.gone) * 1000, ready=True, visible=True, w=self.size_now[0], h=self.size_now[1])]
            if path == "/state":
                if body:
                    self.n = body["clear"]; self.put(type="shows", clear=self.n)
                return dict(clear=self.n)
            return dict(next=len(self.log), events=self.log[int(path.split("=")[1]):])

    def ready(play, bus=PretendBus, sag=(1.8, 2.0), hard=False, **kw):
        r, b = fresh(play=play, stick=1.3, bus=bus, sag=(0.0, *sag, 0.0)); s = r.s; s.surface, s.fwd, s.tilt = ipad.SURFACE, ipad.FWD, ipad.TILT; s.forget_paper()
        really = copy.deepcopy(s); b.paper = (0.75, 0.05, -0.1); b.deepest = 9; b.hard = hard
        return r, b, really, kw
    if sys.argv[2:3] == ["faults"]:
        stopped = []
        def case(name, play, want, limit, ask=None, **kw):
            r, b, really, kw = ready({**PLAY, **GUESSES}[play], **kw); scr = PretendScreen(r, b, really, **kw); said = []
            with contextlib.redirect_stdout(io.StringIO()) as out:
                res = R.guarded(r, lambda: (scr.clear(), r.touch(ask(scr) if ask else lambda t: "", say=said.append, screen=scr)))
            r.clock.sleep(1); why = next((l for l in out.getvalue().splitlines() if l.startswith("STOPPED")), ""); deep = -b.deepest * 10
            up = b.tip()[2] - b.ground(b.tip()) > 0.8
            g = np.array([(x, y) for x in (.1, .5, .9) for y in (.1, .5, .9)]); off = np.linalg.norm(r.s.to_table(g) - really.to_table(g), axis=1).max() * 10
            if want[:1] == "?":                        # may stop, but only for this reason
                want = want[1:] if res == "stopped" else ""
            good = (res == "stopped") == bool(want) and (not want or want in why) and deep < limit and b.push < 8 and up and (bool(want) or off < 1)
            ok(f"{name} (play {play})", good, f"{scr.taps} taps, at most {deep:.1f} mm deep{f', motors aim {b.push:.1f} mm past the glass' if b.hard else ''}; " + ((why[:75] + " ... " + why[-70:] if len(why) > 150 else why) if why else f"accepted, page within {off:.1f} mm; " + next((t for t in said if "Back at" in t), "")))
        def finger(scr):
            asked = []
            def ask(t):
                asked.append(1)
                if len(asked) == 2:
                    scr.put(type="down", x=.8, y=.3)
                return ""
            return ask
        if sys.argv[3:4] == ["zeros"]:                 # a wrong length and wrong joint zeros: the taps, then does a line land where it should?
            class Zeros(PretendBus):
                zero = np.zeros(4)
                def tip(self, y=None):
                    return super().tip((self.y if y is None else y) + self.zero)
            line = np.linspace((.15, .2), (.85, .8), 4); n = (line[-1] - line[0]) / np.linalg.norm(line[-1] - line[0])
            for play in sys.argv[4:] or ["small"]:
                for name, pen, zero, out, left, *higher in (("nothing wrong", (0, 0, 0), (0, 0, 0, 0), 0, 0), ("glass 6 mm higher", (0, 0, 0), (0, 0, 0, 0), 0, 0, 0.6), ("glass 10 mm higher", (0, 0, 0), (0, 0, 0, 0), 0, 0, 1.0),
                                                   *((f"glass {k} mm higher, arm hangs half as much", (0, 0, 0), (0, 0, 0, 0), 0, 0, k / 10, 0.0) for k in (11, 13, 15)), ("pencil 1.5 cm longer, iPad 1 cm nearer", (1.5, 0.3, 0), (0, 0, 0, 0), -1, 0.5),
                                                   ("elbow 4 deg off", (0, 0, 0), (0, 0, -4, 0), 1.5, 0), ("shoulder, elbow, wrist off, pencil 1 cm longer", (1, 0, 0), (1, 2, -3, 2), 1.5, -1)):
                    r, b, really, kw = ready({**PLAY, **GUESSES}[play], bus=Zeros, hard=True, sag=(0.9, 1.0) if len(higher) > 1 else (1.8, 2.0)); b.zero = np.array(zero, float); b.pen = list(np.array(r.s.pen) + pen); really.fwd += out; really.left += left; b.paper = (b.paper[0] + sum(higher), *b.paper[1:])
                    scr = PretendScreen(r, b, really); said = []; far = ends = 99.0
                    def both():
                        scr.clear(); r.touch(lambda t: "", say=said.append, screen=scr)
                        scr.clear(); r.stroke(draw.plan(line, r.s))
                    with contextlib.redirect_stdout(io.StringIO()) as text:
                        res = R.guarded(r, both)
                    r.clock.sleep(1); drawn = [np.array(e["points"])[:, :2] for e in scr.log if e["type"] == "stroke"][-1:]
                    if res != "stopped" and drawn:
                        far, ends = np.abs((drawn[0] - line[0]) @ [-n[1], n[0]]).max() * 120, max(np.linalg.norm(drawn[0][0] - line[0]), np.linalg.norm(drawn[0][-1] - line[-1])) * 120
                    why = next((l for l in text.getvalue().splitlines() if l.startswith("STOPPED")), ""); words = next((t for t in said if t.startswith("The iPad lies")), "")
                    ok(f"zeros: {name} (play {play})", res != "stopped" and far < 3 and ends < 6, (why[:260] or f"line within {far:.1f} mm sideways, ends within {ends:.1f}; motors aim at most {b.push:.1f} mm past the glass") + "; " + words)
            return
        if sys.argv[3:] == ["healthy"]:                # nothing is wrong: none of these may be refused
            for play in ("small", "elbow 1", "elbow 2", "large", "shoulder"):
                case("hangs as recorded", play, "", 5, bus=RecordedBus)
                case("hangs as recorded, glass does not give", play, "", 5, bus=RecordedBus, hard=True)
                for sag in ((1.8, 2.0), (3.0, 1.0)):
                    case(f"hangs {sag[0]}/{sag[1]} deg, more with reach", play, "", 5, bus=GrowingBus, sag=sag)
                for sag in ((2.5, 2.5), (1.0, 4.0)):   # more than was ever recorded: the far edge may be out of reach
                    case(f"hangs {sag[0]}/{sag[1]} deg, more with reach", play, "?hangs more than planned", 5, bus=GrowingBus, sag=sag)
            return
        for play in ("small", "elbow 1", "elbow 2"):
            case("undisturbed", play, "", 4.5)
        for play in ("small", "elbow 1", "elbow 2", "large", "shoulder"):
            for tap in ((1, 2, 5) if play == "small" else (2,)):
                case(f"does not feel the pen from tap {tap} on, glass does not give", play, "reports nothing", 5, bus=RecordedBus, hard=True, deaf=tap)
        case("silent for 3 s at the 2nd tap, then back", "elbow 1", "", 4.5, gone_after=2, gone_for=3)
        case("leaves full screen at the 3rd tap", "elbow 1", "changed its size", 4.5, resized=3)
        case("goes silent at the 1st tap, a person pressing Enter", "elbow 1", "went silent", 4, gone_after=1)
        case("goes silent at the 2nd tap", "elbow 1", "went silent", 4, gone_after=2)
        case("goes silent at the 4th tap", "elbow 2", "went silent", 4, gone_after=4)
        def finger(scr):
            asked = []
            def ask(t):
                asked.append(1)
                if len(asked) == 2:
                    scr.put(type="down", x=.8, y=.3)
                return ""
            return ask
        for t in (0.5, 2.0):
            case(f"every tap reported twice, {t} s apart", "elbow 1", "", 4.5, twice=t)
        case("a finger on the glass before the 1st tap", "elbow 1", "cm from the pen", 4.5, ask=finger)
        for d in (0.6, 0.35, 0.25):
            case(f"slides {d * 10:.1f} mm at the 3rd tap", "elbow 1", "sli", 4.5, slide=d)
        return
    strokes = np.concatenate([draw.circle(), draw.square(), draw.scribbles(8)])
    given = next((a for a in sys.argv[2:] if a.endswith(".npy")), None)      # your own strokes: one case, and a picture
    if given:
        strokes = np.load(given)
    recorded, hard = "recorded" in sys.argv, "hard" in sys.argv; bus = RecordedBus if recorded else PretendBus
    which = [a for a in sys.argv[2:] if a[0] not in "0." and a not in (given, "recorded", "hard") and a[:3] != "at="] or ["small", "elbow 1"]; press = float(next((a for a in sys.argv[2:] if a[0] in "0." and a != given), ipad.PRESS))
    for name, play in ((n, {**PLAY, **GUESSES}[n]) for n in which):
        places = ((0, 0, 0), (0.8, -1.0, 3.0), (-0.7, 0.9, -4.0)); at = [int(a[3:]) for a in sys.argv if a[:3] == "at="] or ([1] if given else [0, 1, 2])
        for df, dl, turn in (places[k] for k in at):
            r, b = fresh(play=play, stick=1.3, bus=bus); s = r.s; s.surface, s.fwd, s.tilt = ipad.SURFACE, ipad.FWD, ipad.TILT; s.forget_paper()
            really = copy.deepcopy(s); really.fwd += df; really.left += dl; really.turn += turn
            b.paper = (0.75, 0.05, -0.1); b.hard = hard; scr = PretendScreen(r, b, really); said, asked = [], []
            res = R.guarded(r, lambda: (scr.clear(), r.touch(lambda t: asked.append(1) or "", say=said.append, screen=scr)))
            good = res != "stopped"; off, pieces, inked, broken, deep, tapped = [], [], [], [], 9, -b.deepest * 10
            if good:
                scr.clear()
                for c in strokes:
                    n0 = len(scr.strokes()); r.stroke(draw.plan(c, r.s, press=press)); got = scr.strokes()[n0:]
                    p = draw.bezier(c, 400); pieces.append(len(got))
                    if not got:
                        continue
                    d = np.sqrt((((np.concatenate(got)[:, None, :2] - p[None]) * SIZE * 10) ** 2).sum(-1))
                    off.append(np.median(d.min(1))); inked.append((d.min(0) < 6).mean())
                    if len(got) > 1:
                        broken.append("+".join(f"{(g[-1, 4] - g[0, 4]) / 1000:.2f}" for g in got) + " s")
                # The likely arm must draw every stroke in one piece. A loose elbow lifts the pen at some reversals, which
                # is a KNOWN WEAKNESS: the broken strokes are counted in the line below, not judged. Judged there: no
                # stroke lost, nothing deeper than the floor, the line in its place.
                good = (pieces.count(1) == len(pieces) and min(inked) > 0.9) if name == "small" else pieces.count(0) == 0
            off, deep = np.array(off or [99]), min(deep, b.deepest)
            if given and good:
                import cv2
                want = ipad.ink([np.c_[draw.bezier(c, 200), np.zeros(200), np.full(200, 1.2), np.zeros(200)] for c in strokes], 600)
                two = np.hstack([want, np.zeros((600, 20)), ipad.ink(scr.strokes(), 600)])
                cv2.imwrite(str(HERE / f"out/ipad_sim_{name.replace(' ', '')}.png"), np.round(255 * (0.8 - 0.75 * two)).astype(np.uint8)); print(f"  {r.clock.t / 60:.1f} min of arm time")
            ok(f"iPad {df * 10:+.0f} mm out, {dl * 10:+.0f} mm left, {turn:+.0f} deg, play {name}", good and np.median(off) < (1.5 if name == "small" else 2.5) and deep > -draw.FLOOR,
               f"{len(strokes)} strokes: {pieces.count(1)} in one piece, {len(broken)} broken {broken[:3]}, {pieces.count(0)} never touched; line off by {np.median(off):.2f} mm (median), {off.max():.2f} worst; at most {tapped:.1f} mm deep tapping, {-deep * 10:.1f} drawing{f', motors aim {b.push:.1f} past the glass' if hard else ''}; {len(asked)} Enters; " + next((t for t in said if "iPad lies" in t), "")[:75])


def brush_check(n=600):
    ok = lambda name, good, more="": print(f"  {'pass' if good else 'FAIL'}  {name}  {more}")
    s = Setup.load(); rng = np.random.default_rng(0)
    c = np.load(SKETCH, allow_pickle=False).reshape(-1, 4, 2).astype(float)
    c = c[rng.choice(len(c), n, replace=False)]
    c = np.concatenate([c, rng.uniform(0, 1, (n, 4, 1))], 2)
    st, why, slope, ends = [], Counter(), [], []
    for k in c:
        try:
            t = draw.plan(k, s)
        except draw.Refused as e:
            why[str(e).split(":")[0]] += 1; continue
        d = t.phase == "draw"
        w = t.want[d]; go = np.linalg.norm(np.diff(w[:, :2], axis=0), axis=1) * SIZE * 10; dz = -np.diff(w[:, 2]) * 10
        slope.append((dz - draw.PRESS_IN * go).max()); slope.append((-dz - draw.PRESS_OUT * go).max()); ends.append(np.abs(w[[0, -1], 2]).max())
        st.append(t.stats)
    eh = np.concatenate([x["err_h_mm"] for x in st])
    print(f"{n} real sketch strokes with random pressure: {len(st)} planned, refused {dict(why) or 'none'}")
    ok("planned height within 0.3 mm", eh.max() < 0.3, f"median / 95% / worst {np.percentile(eh, 50):.2f} / {np.percentile(eh, 95):.2f} / {eh.max():.2f} mm")
    low = min(x["lowest_cm"] for x in st) * 10; floor = draw.brush_floor(s, s.deep) * 10
    ok("floor", low > -floor, f"lowest goal {low:.1f} mm, floor -{floor:.1f}")
    ok("bristles trail: deeper and higher only while moving", max(slope) < 0.06 and max(ends) < 0.1, f"over the slopes by at most {max(slope):.2f} mm a tick; first and last depth at most {max(ends) * 10:.2f} mm")
    cut = np.array([x["press_cut"] for x in st])
    print(f"        the taper costs {cut.mean():.2f} of pressure on average, up to {cut.max():.2f}: sketch strokes are short")
    c, info, extra = draw.load(str(HERE / "session/brush.npy"))
    import session_strokes as SS
    near = min(SS.far(c[i], c[j]) for i in range(len(c)) for j in range(i) if info[i]["sheet"] == info[j]["sheet"])
    ok("session: 96 strokes, none within 8 mm of another (middle to middle)", len(c) == 96 and near >= 8, f"nearest {near:.1f} mm")
    group = {}
    for k, m in zip(c, info):
        group.setdefault((m["kind"], m["shape"] if m["kind"] == "test" else 0), []).append(k - np.r_[k[0, :2], 0])
    ok("session: every test, light and heavy stroke always has the same shape and pressure", len(group) == 4 and max(np.abs(np.array(g) - g[0]).max() for g in group.values()) < 1e-6)
    T = [(k, m) for k, m in zip(c, info) if m["kind"] == "test"]
    ok("session: test strokes follow the stroke in their label", all(m["after"][0] == m["label"][2] for _, m in T) and sum(m["label"][2] == "H" for _, m in T) == 24)
    spots = lambda s, o, b: sorted(tuple(np.round(k[0, :2] * 1200)) for k, m in T if m["shape"] == s and m["label"][2] == o and m["block"] // 2 == b)
    ok("session: in every pair of sheets the same spots after light and after heavy", all(spots(s, "L", b) == spots(s, "H", b) and len(spots(s, "L", b)) == 2 for s in (0, 1) for b in range(6)))
    for bad, text in ((np.c_[c[0][:, :2], [0, 1.2, 1, 0]], "pressure 1.2"),):
        try:
            draw.plan(bad, s); ok("refuses " + text, False)
        except draw.Refused:
            ok("refuses " + text, True)
    s.soft = 0.6
    try:
        draw.plan(c[0], s); ok("refuses a 6 mm soft tip", False)
    except draw.Refused:
        ok("refuses a 6 mm soft tip", True)


# Half the play (deg), as three different fits of the old recordings give it: the big one sits in the elbow or the shoulder
GUESSES = {"elbow 1": (0.2, 0.3, 0.95, 0.4), "elbow 2": (0.2, 0.1, 1.15, 0.45), "shoulder": (0.2, 0.95, 0.1, 0.45)}


def height_check(sheets=2):
    """The session on the pretend arm, through the same code that will drive the real one."""
    import tempfile
    R, REAL, fresh, person = pretend()
    c, info, extra = draw.load(str(HERE / "session/brush.npy"))
    c, info = c[:12 * sheets], info[:12 * sheets]

    class Eye:                                              # a camera that sees blank paper
        def page(self, path):
            return np.full((224, 224), 0.9, np.float32), "pretend photo"
    keep = None
    for name, play in GUESSES.items():
        for hold in (True, False):
            r, b = fresh(soft=1.5, play=play, stick=1.3)
            off = r.touch(person(b), say=lambda *a: None)
            r.hold, b.deepest, real, true = hold, 9.0, r.follow, []

            def spy(raw, phase, floor, watch=True, tr=None, send=r.send):
                got = []

                def also(g, f):
                    send(g, f); t = b.tip(); got.append((b.ground(t) - t[2], *r.s.to_page(t[:2])))
                r.send = also
                try:
                    real(raw, phase, floor, watch, tr)
                finally:
                    r.send = send
                if tr is not None:
                    got, k = np.array(got), np.where(tr.phase == "draw")[0]; k = k[k + R.TRAIL < len(got)]
                    path = tr.want[k, :2]
                    side = np.sqrt((((got[k + R.TRAIL, None, 1:] - path[None]) * SIZE * 10) ** 2).sum(-1)).min(1)
                    true.append((got[k + R.TRAIL, 0] * 10, -tr.want[k, 2] * 10, side))
            r.follow = spy
            plans = [draw.plan(k, r.s, speed=i["speed_mm_s"]) for k, i in zip(c, info)]
            book = R.Book(Path(tempfile.mkdtemp()), r.s, dict(extra, mode="paper", hold=hold))
            res = R.guarded(r, lambda: R.session(r, plans, list(c), info, extra, book, Eye(), ask=lambda t: r.clock.sleep(6.0) or "", say=lambda *a: None))
            if not (book.out / "session.npz").exists():
                print(f"play mostly in {name:8s}, {'steered by the encoders' if hold else 'goals only            '}: STOPPED in the first strokes, too deep"); continue
            z = dict(np.load(book.out / "session.npz", allow_pickle=False)); n = len(z["label"])
            true = [x for i, x in enumerate(true) if i % 15 >= 3][:n]                        # without the priming strokes
            e = np.concatenate([a - w for a, w, _ in true]); side = np.concatenate([x[2] for x in true]); w = np.concatenate([x[1] for x in true])
            rs = lambda y: np.interp(np.linspace(0, 1, 40), np.linspace(0, 1, len(y)), y)
            lab = {str(l): rs(true[i][0]) for i, l in enumerate(z["label"])}
            twin = [(l, l.replace("H.", "L.")) for l in lab if l[0] == "S" and "H." in l and l.replace("H.", "L.") in lab]      # the same stroke, two cells apart
            pair = [np.sqrt(np.mean((lab[x] - lab[y]) ** 2)) for x, y in twin]
            M = np.array([[rs(true[i][0] - true[i][1]) for i, l in enumerate(z["label"]) if str(l) == n] for n in lab]); M = {n: m[0] for n, m in zip(lab, M) if len(m)}
            both = [(M[x], M[y]) for x, y in twin]
            shared = sum((x * y).mean() for x, y in both) / sum(((x ** 2 + y ** 2) / 2).mean() for x, y in both)
            slope = np.polyfit(w, w + e, 1)[0]
            g = z["gap"]; first = np.array([i["after"] == "priming" for i in info[:n]])
            print(f"play mostly in {name:8s}, {'steered by the encoders' if hold else 'goals only            '}: {'STOPPED after ' + str(n) + ' strokes; ' if res == 'stopped' else ''}depth off by {np.sqrt((e ** 2).mean()):.2f} mm rms "
                  f"({np.percentile(e, 5):+.1f} to {np.percentile(e, 95):+.1f}), bias {e.mean():+.2f}; 1 mm asked gives {slope:.2f}; two copies differ by {np.median(pair):.2f} mm (worst {max(pair):.2f}), {100 * shared:.0f}% of the error is the same in both; "
                  f"beside the line {np.median(side):.2f} median, {np.percentile(side, 95):.2f} at 95%; no contact {100 * ((w > 0.3) & (w + e < 0)).sum() / (w > 0.3).sum():.0f}% ; deepest {np.max(w + e):.1f} mm; "
                  f"steps told apart in 3 mm: {1 + 3 / (2.8 * e.std()):.1f}; gaps {g[~first].min():.2f}-{g[~first].max():.2f} s, after priming {g[first].min():.0f}-{g[first].max():.0f}")
            keep = book
    book = keep or book
    log = json.loads((book.out / "log.json").read_text()); k = log["strokes"][1]
    print("log.json:", {a: (v if np.isscalar(v) or v is None else f"{len(v)} rows") for a, v in k.items()}, f"{(book.out / 'log.json').stat().st_size / 1e6:.1f} MB")
    print("session.npz:", {a: (v.dtype.str, v.shape) for a, v in z.items()})


def log_check(run):
    log = json.loads((Path(run) / "log.json").read_text()); deep = log["setup"]["deep"] * 10
    num = lambda x: np.array([[np.nan if v is None else v for v in p] for p in x], float)
    err, by = [], {}
    for k in log["strokes"]:
        p, m = num(k["planned_xyp"]), num(k["measured_xyp"])
        e = (m - p) * [SIZE * 10, SIZE * 10, deep]; err.append(e); by[k["label"]] = m[:, 2] * deep
        print(f"{k['order']:3d} {k['label']:12s} {'' if k['seconds_since_previous'] is None else format(k['seconds_since_previous'], '.1f') + ' s'}  depth off {np.sqrt(np.nanmean(e[:, 2] ** 2)):.2f} mm rms, "
              f"{np.nanmean(e[:, 2]):+.2f} on average; place off {np.nanmedian(np.hypot(e[:, 0], e[:, 1])):.2f} mm; loop late {k['loop_late_s'] * 1000:.0f} ms")
    e = np.concatenate(err); sd = np.nanstd(e[:, 2])
    pairs = [np.sqrt(np.nanmean((by[l] - by[l.replace("H.", "L.")]) ** 2)) for l in by if l[0] == "S" and "H." in l and l.replace("H.", "L.") in by]
    print(f"All: depth off by {np.sqrt(np.nanmean(e[:, 2] ** 2)):.2f} mm rms, {np.nanmean(e[:, 2]):+.2f} on average. Steps told apart in {deep:.0f} mm: {1 + deep / (2.8 * sd):.1f}."
          + (f" Two copies of a stroke differ by {np.median(pairs):.2f} mm (worst {max(pairs):.2f})." if pairs else ""))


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
    elif what == "ipad":
        ipad_check()
    elif what == "faults":
        fault_check()
    elif what == "brush":
        brush_check()
    elif what == "log":
        log_check(sys.argv[2])
    elif what == "height":
        height_check(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    else:
        sys.exit(f"no check called {what!r}: sketch, random, servo, rig, ipad, faults, brush, log, height")
