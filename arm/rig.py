"""Everything that really moves the arm. Nothing here runs without --i-may-move-the-arm.

    source ~/so101/config.sh
    $PY rig.py handoff --i-may-move-the-arm     # jaws open, level, facing the camera: put the marker or brush in
    $PY rig.py grip    ...                      # close on the marker
    $PY rig.py point P1 ...  /  point P2        # hold the tip 1 cm above a cross, to slide the sheet under it
    $PY rig.py touch   ...                      # find the paper's height at five points, Enter by Enter
    $PY rig.py photo-pose ...                   # out of the camera's way
    $PY rig.py release ...                      # open the jaws (hold the marker)
    $PY rig.py park    ...                      # fold up and switch the motors off (marker out first)
    $PY rig.py upright ...                      # marker stays in: stand up, its tip high above the arm's own base, and hold
    $PY rig.py fold    ...                      # marker stays in: from `upright` fold back and switch the motors off. The tip ends about 40 cm up, above the base

draw.py's `air` and `paper` call run() below. The motor driver, the unfolding and the grip are the
Geometry Dash project's arm.py (tested on this arm), imported and not changed.

Safety, in the order it acts:
  1. draw.plan refuses a stroke before anything moves (reach, speed, floor).
  2. Rig.send, the only place that writes joint goals, works out where the rounded goals put the pen and
     refuses any below the floor: 6 mm under the last first touch on paper, 2 cm above it in air mode. For a
     brush the floor is 2 mm under its deepest press (5 mm for a 3 mm press; draw.brush_floor says why). It also
     refuses a goal more than MAX_STEP from the last one that reached the motors. After a pause in the loop the
     stroke goes on at its own pace; it does not hurry to catch up.
  3. While moving: a joint more than BEHIND off its goal (looked at 10 times a second), or a jump in load
     (25 times a second on the way down, 10 while drawing), stops it. On paper, so does a tip that the encoders
     see HIGH above its plan. A position that does not fit the last ones is read twice more first (checked_arm).
  4. A brush that the encoders see below that floor stops the stroke too.
  5. After any stop, any error and after Ctrl+C, the pen is lifted 2 cm straight up and the arm holds. The lift
     needs no readings, and a second Ctrl+C does not cut it short. Not with hands at the jaws (NO_LIFT).
Not caught: a light push. On 21 Dec 4 mm of pressing did not show in the loads. The floor is what protects.

Brush strokes are steered (Rig.follow with `tr`): 25 times a second the encoders say where the tip really is,
and shoulder, wrist and base are nudged until its height and place are right. The elbow stands still. The
nudge is at most HOLD_DEG a joint and never lowers a goal by more than HOLD_DOWN. NOT tested on the real arm.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import draw  # noqa: E402
import geom  # noqa: E402
from page import SIZE, Setup  # noqa: E402

ARM = geom.kin.ARM
UPRIGHT = (0.0, -96.0, 72.0, -70.0, geom.ROLL)      # deg. Marker tip about 45 cm up and 3 cm in front of the base
BEHIND = 110            # motor units (9.7 deg). At rest the elbow alone sits up to 5 deg off its goal
LOAD_TOUCH = 200        # 0.1 % units: load jump that stops a slow touch-down. With nothing touched, gear friction turning round swings the shoulder's
#                         and elbow's by 88 to 160 (24 Dec, real arm: 60 and then 120 stopped good touch-downs). The elbow holds the arm up with
#                         about 180, which hangs it 2 cm, so 200 is about 3 N at the tip
LOAD_ABOVE = 250        # while lowered over the next touch point, still 1.5 cm or more above where the last touch says the glass is. Far out
#                         the arm's own weight turned the shoulder's load by 160 there, with nothing touched
LOAD_STROKE = 320       # the same while drawing. 24 Dec, real arm at factory stiffness, 4.5 mm press: the elbow swung by 250 in a good line, most of it
#                         friction; if it were all push, 320 would be about 5 N at the tip
HANGS = 3.0             # cm the tip may be beside its goal at a touch. The elbow 5 deg off, seen on this arm, gives 2.3
STEP = 0.05             # cm per Enter in `touch`
FIRST_FLOOR = 1.0       # cm past the expected touch that the very first point may go: only a ruler says where it is
# On the iPad a touch stops the way down, and DEAF and LOAD_TOUCH limit the push. So these three only have to catch a wrong setup, and
# leave room for what the real arm does (24 Dec): it hangs 11 to 27 mm over the same point, depending on how it came there.
GLASS_NEAR, DEAF_ABOVE = 0.4, 1.5   # cm above the last tap's height from where on DEAF counts, and what counts higher up: 11 mm above the glass
#                         the goal got 7 mm ahead with nothing touched, because the joints stuck
HOVERS = 3.5             # cm the pen may hang below its goal over the first point (paper: 2.4)
GOAL_FLOOR = 1.2         # cm a goal may go past the height worked out from the hang while hovering
SANK = 4.0               # mm the joints may see the first point higher or lower when it is touched again
GLASS_FLOOR = 0.8       # cm the encoders may see the pen under the last tap on the iPad while it reports nothing
DEAF = 0.6               # cm the goal may get ahead of the pen before it counts as standing on glass that does not feel it. In the air the real
#                         arm's hang wanders by 4 mm as its joints stick (24 Dec); its own weight hangs it 2 cm, so 6 mm is about 1 N
ASKEW, UNEVEN = 12, 3     # mm the joints may see the taps on the iPad beside where it felt them (6 on the real arm: its reach is not quite what
#                         the joint zeros say); mm of that which may be left once it is evened out over the page
SLID, ASTRAY = 2.0, 4.0 # mm the iPad may seem to have slid between its first and last tap; cm the first tap may lie from the pen
HOLD = 5.0              # brush: the nudge grows by this many times the error per second
HOLD_DEG = 3.0          # deg, the most it may move a joint's goal
HOLD_DOWN = 0.15        # cm, the most it may lower a goal: with 0.5 mm of rounding this stays above the floor
MAX_STEP = 34           # motor units (3 deg) between two goals: travel needs 10, the steering up to 25 more
BACK = 171              # motor units (15 deg): the most a stop may move one joint's goal, to where the joint is
JUMP = 17               # motor units (1.5 deg) a joint may move between two readings beyond what its goal did
HIGH = {"down": 0.8, "draw": 1.2}      # cm the encoders may see the tip above its plan. A loose elbow alone gives 0.8 in a line
LATE = 0.04             # s the loop may fall behind and still catch up; more than that shifts the rest of the path
NO_LIFT = ("grip", "release", "park", "upright", "fold")      # a stop here only holds: hands at the jaws, or the arm folded
AGAIN = 2               # times a line is drawn again if the iPad shows less than half of it
TRAIL = 4               # ticks (80 ms) by which the arm trails its goals
SPARE = 2.5             # s added to the longest way between two strokes, for the photo
SCRAP_GAP = 30.0        # s from the last priming stroke to the first stroke of a sheet, if the person is quick
TOUCH_AT = [(0.1, 0.1), (0.9, 0.1), (0.5, 0.5), (0.1, 0.9), (0.9, 0.9)]


class Stop(RuntimeError):
    pass


def load_stop(phase, loads, base):
    """The load-stop hook: given the phase, the loads now and at the start of the descent (0.1 % units,
    lift, elbow, wrist), return why to stop, or None. Replace Rig.hook to change it."""
    if base is None or phase not in ("down", "draw", "touch", "above"):
        return None
    d = np.array(loads) - np.array(base)
    lim = LOAD_ABOVE if phase == "above" else LOAD_TOUCH if phase == "touch" else LOAD_STROKE
    if np.abs(d).max() > lim:
        return f"load on {ARM[1 + int(np.abs(d).argmax())]} changed by {d[np.abs(d).argmax()] / 10:+.0f} %: pushing on something?"
    return None


def gd_arm():
    spec = importlib.util.spec_from_file_location("gd_arm", HERE.parents[1] / "geometry_dash" / "arm.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m.Arm = checked_arm(m.Arm)
    return m


def middle(reads):
    return {j: sorted(x[j] for x in reads)[len(reads) // 2] for j in reads[0]}


def checked_arm(Arm):
    """That project's Arm, but a position is believed only if it fits the goals or comes twice out of three times.
    Its own moves (unfolding, folding, the jaws) copy a reading into the goals when a joint seems stuck, so one
    wrong reading would throw the arm."""
    class Checked(Arm):
        def raw(self, suspicious=False):
            r = super().raw()
            if not suspicious and self.goal and all(abs(r[j] - self.goal[j]) <= BEHIND for j in ARM):
                return r
            return middle([r, super().raw(), super().raw()])

        def park(self):
            """The shared folding code reads the pose once and moves from there: give it the middle of three."""
            bus = self.bus

            class Thrice:
                def __getattr__(self, name):
                    return getattr(bus, name)

                def sync_read(self, what, *a, **k):
                    return middle([bus.sync_read(what, *a, **k) for _ in range(3)]) if what == "Present_Position" else bus.sync_read(what, *a, **k)
            self.bus = Thrice()
            try:
                super().park()
            finally:
                self.bus = bus
    return Checked


class Rig:
    last = []               # the readings of the stroke under way

    def __init__(self, arm, s: Setup, clock=time):
        self.arm, self.s, self.clock, self.hook = arm, s, clock, load_stop
        self.pen = True         # is a marker in the jaws?
        self.rows = []          # one per reading: seconds, phase, planned, sent and measured joint angles, loads
        self.hold = True        # steer brush strokes, and strokes on glass, by the encoders
        self.steady = None      # steady.py's numbers: lines on the iPad are then steered by it instead
        self.lifted = None      # clock time at which the last stroke left the paper
        self.worst_late = 0.0   # s by which the 50-a-second loop fell behind, at worst

    # -- reading
    def goal5(self):
        return np.array([self.arm.goal[j] for j in ARM])

    def now5(self, suspicious=False):
        r = self.arm.raw(suspicious)
        return np.array([r[j] for j in ARM])

    def height(self, raw5):
        """cm of the pen tip above the paper for motor units (goals: above the first-touch goal)."""
        s = self.s
        tip = geom.pen_tip(geom.unraw(raw5)[None], s.pen if self.pen else (0, 0, 0))[0]
        return float(tip[0, 2] - s.plane(s.to_page(tip[:, :2]))[0])

    def seen(self, raw5):
        """cm above the paper as the encoders see it (after rig.py touch), and where on the table."""
        tip = geom.pen_tip(geom.unraw(raw5)[None], self.s.pen)[0]
        return float(tip[0, 2] - self.s.aim(self.s.to_page(tip[:, :2]), np.zeros(1))[0, 2]), tip[0]

    def nudged(self, q, add):
        """Motor units for planned angles `q` (deg) plus the nudge, which may lower the tip by HOLD_DOWN at most."""
        plan = self.height(draw.height_first(q[None], self.s)[0])
        for _ in range(4):
            g = q.copy(); g[:4] = np.clip(g[:4] + add, geom.LIM[:, 0], geom.LIM[:, 1])
            r = draw.height_first(g[None], self.s)[0]
            down = plan - self.height(r)
            if down <= HOLD_DOWN:
                return r
            add = add * [1, 0.9 * HOLD_DOWN / down, 1, 0.9 * HOLD_DOWN / down]
        return draw.height_first(q[None], self.s)[0]

    def loads(self):
        l = self.arm.bus.sync_read("Present_Load", normalize=False, num_retry=2)
        return [int(l[j]) for j in ARM[1:4]]

    # -- the only writer of joint goals
    def send(self, raw5, floor, tries=0):
        """-> did it reach the motors? A lost packet is fine, the next one catches up: arm.goal stays the last goal
        that was really sent, so after many lost ones the next is a big step and refused."""
        old = self.goal5()
        h = self.height(raw5)
        if h < floor - 1e-6 and h < self.height(old) - 1e-6:       # moving up from below is allowed
            raise Stop(f"a goal {h:.2f} cm from the paper is below the floor ({floor:.2f} cm): not sent")
        step = np.abs(np.asarray(raw5) - old)
        if step.max() > MAX_STEP:
            raise Stop(f"a goal {step.max() / geom.kin.K:.0f} deg away on {ARM[int(step.argmax())]} in one step: not sent")
        goal = {**self.arm.goal, **{j: int(v) for j, v in zip(ARM, raw5)}}
        try:
            self.arm.bus.sync_write("Goal_Position", goal, normalize=False, num_retry=tries)
        except Exception:  # noqa: BLE001
            return False
        self.arm.goal = goal
        return True

    def back_off(self, j, now):
        """Stop pushing with joint `j`: aim it at where it is. Not if that brings the tip lower near the paper, and
        not if it is further off than a blocked joint can get before it is noticed: then the reading is wrong."""
        g = self.goal5(); h = self.height(g)
        g[j] = now[j]
        if self.height(g) < min(h, 1.0) - 1e-6 or abs(now[j] - self.arm.goal[ARM[j]]) > BACK:
            return
        goal = {**self.arm.goal, ARM[j]: int(now[j])}
        self.arm.bus.sync_write("Goal_Position", goal, normalize=False, num_retry=3)
        self.arm.goal = goal

    def follow(self, raw, phase, floor, watch=True, tr=None, until=None):
        """Send goals at draw.RATE. Stops with Stop. tr: the stroke these goals belong to (for the log, and to
        steer a brush). until: asked with every reading; when it says True, stay at this goal. -> number of the last goal sent"""
        t0, base, hits, low, high, last, seen = self.clock.perf_counter(), None, 0, 0, 0, None, None
        self.first = {}         # clock time at which each phase really began
        steer = tr is not None and tr.aim is not None and self.hold and bool(self.s.paper_measured)
        add, fade, guide = np.zeros(4), 1.0, None
        if self.steady is not None and tr is not None and tr.mode == "paper" and tr.pressure is None and self.s.paper_measured:
            from steady import Steer
            guide, steer = Steer(tr, self.s, self.steady, self.height), False

        def pace(k):
            """After a long pause go on from here at the planned speed."""
            nonlocal t0
            late = self.clock.perf_counter() - t0 - (k + 1) / draw.RATE
            self.worst_late = max(self.worst_late, late)
            if late > LATE:
                t0 += late
        for k, g in enumerate(raw):
            if steer and add.any() and phase[k] != "in":
                fade = max(0.0, fade - 1 / draw.RATE) if phase[k] == "out" else 1.0       # let go of it over 1 s
                g = self.nudged(tr.deg[k], add * fade)
            if guide:
                g = guide.goal(k, self.now5() if phase[k] not in ("in", "out") else None)
            self.first.setdefault(str(phase[k]), self.clock.perf_counter())
            self.send(g, floor)
            fine = tr is not None and phase[k] not in ("in", "out")
            if (k % 2 == 0 or guide) if fine or until else k % 5 == 4:
                now = self.now5()
                if seen is not None and np.abs((now - seen[0]) - (g - seen[1]))[:4].max() > JUMP:
                    now = self.now5(suspicious=True)
                seen = now, np.array(g)
                pace(k)
                t = self.clock.perf_counter() - t0
                self.rows.append((round(t, 3), str(phase[k]), (tr.deg[k] if tr is not None else geom.unraw(raw[k])).round(3).tolist(),
                                  geom.unraw(g).round(3).tolist(), geom.unraw(now).round(3).tolist(), last))
                if steer and phase[k] in ("across", "down", "draw") and k >= TRAIL and not np.isnan(tr.aim[k - TRAIL, 0]):
                    q, a = geom.unraw(now), tr.aim[k - TRAIL]
                    want, m = geom.solve_still(a[:3], q[2], a[3], self.s.pen)
                    if m[0] > 0:
                        miss = want[0, :4] - q[:4]; miss[2] = 0
                        add = np.clip(add + HOLD * 2 / draw.RATE * miss, -HOLD_DEG, HOLD_DEG)
                if fine and tr.aim is not None and tr.mode == "paper" and self.s.paper_measured:
                    h = self.seen(now)[0]
                    low = low + 1 if h < floor else 0
                    if low >= 2:
                        raise Stop(f"the encoders see the pen {-h * 10:.1f} mm under first touch, below the floor ({-floor * 10:.1f} mm)")
                if fine and tr.mode == "paper" and self.s.paper_measured and phase[k] in ("down", "draw") and k >= TRAIL:
                    over = self.seen(now)[0] - max(0.0, self.height(raw[k - TRAIL]))       # glass holds the tip at 0, however deep the goal
                    high = high + 1 if over > HIGH[str(phase[k])] else 0
                    if high >= 2:
                        raise Stop(f"the tip is {over * 10:.0f} mm higher than it should be ({phase[k]}): something under it?")
                if until and until(now):
                    return k
                off = now - g
                if np.abs(off[:4]).max() > BEHIND:
                    j = int(np.abs(off[:4]).argmax())
                    self.back_off(j, now)
                    raise Stop(f"{ARM[j]} is {off[j] / geom.kin.K:+.0f} deg off its goal ({phase[k]}): something in the way?")
            if watch and (phase[k] == "down" and k % 2 or phase[k] in ("draw", "touch", "above") and k % 5 == 4):
                l = last = self.loads()                            # 25 times a second on the way down
                if base is None and phase[k] != "draw":
                    base = l
                why = self.hook(str(phase[k]), l, base)
                hits = hits + 1 if why else 0
                if hits >= 2:
                    raise Stop(why)
            pace(k)
            self.clock.sleep(max(0.0, t0 + (k + 1) / draw.RATE - self.clock.perf_counter()))
        return len(raw) - 1

    def up(self, cm=2.0):
        """Straight up from the last goal that was sent. Asks for no readings, because it is used after a stop and
        the readings may be what failed. -> did the last goal reach the motors?"""
        P = self.s.pen if self.pen else (0, 0, 0)
        q = geom.unraw(self.goal5())
        tip, tilt = geom.pen_tip(q[None], P)
        n = int(0.8 * draw.RATE)
        z = draw.ease(n)[1:, None] * [0, 0, cm]
        for lean in (0.0, self.s.lean, 2 * self.s.lean):
            path, m = geom.solve(tip + z, tilt[0] - lean * z[:, 2], P)
            if (m > 0).all() and np.abs(path[0] - q)[:4].max() < 3:
                raw = list(geom.raw(path))
                for g in raw + [raw[-1]] * draw.RATE:              # up to a second more if the line is dead
                    sent = self.send(g, -99, tries=2)
                    if sent and g is raw[-1]:
                        break
                    self.clock.sleep(1 / draw.RATE)
                return sent
        return False

    def arrived(self):
        """Is the arm where its goals are? None = it does not answer."""
        try:
            self.clock.sleep(0.3)
            return bool(np.abs(self.now5() - self.goal5())[:4].max() <= BEHIND)
        except Exception:  # noqa: BLE001
            return None

    def goto(self, q, label, clear=1.0):
        """Joint move to `q` (deg), by way of the photo pose if the direct path comes too low."""
        a = geom.unraw(self.goal5())
        home = draw.photo_pose(self.s)
        for way in ([q], [home, q]):
            legs, p = [], a
            for w in way:
                legs.append(draw.travel(p, np.asarray(w, float), limit=30.0)); p = np.asarray(w, float)
            path = np.concatenate(legs)
            h = [self.height(r) for r in geom.raw(path)]
            ends = min(h[0], h[-1], clear)          # it may start or end lower than `clear`, never dip below both
            if min(h) > ends - 0.1 and geom.lowest(path).min() > 2.0:
                self.follow(geom.raw(path), [label] * len(path), min(ends - 0.2, clear), watch=False)
                return
        raise Stop(f"no safe way to {label} from here: the pen or jaws would come too low")

    def sag(self, settle=0.8):
        """Measured minus wanted pen tip, cm (forward, left, up), once the arm is still."""
        self.clock.sleep(settle)
        P = self.s.pen if self.pen else (0, 0, 0)
        r = np.mean([self.now5() for _ in range(5)], 0)
        return (geom.pen_tip(geom.unraw(r)[None], P)[0] - geom.pen_tip(geom.unraw(self.goal5())[None], P)[0])[0]

    # -- finding the paper
    def over(self, xy, h, brush, elbow_up=0.0):
        """Goals for `touch`. A brush is lowered as in a stroke, with the elbow already in its place, because
        coming down any other way leaves the gears elsewhere and the height 2-4 mm off."""
        elbow = self.s.joints(xy, 0.0, trim=False)[0][0, 2] + elbow_up if brush else None
        return self.s.joints(xy, h, trim=False, elbow=elbow)

    def touch(self, ask=input, points=TOUCH_AT, say=print, screen=None):
        """At each point: 3 cm above, then down STEP at a time, once per Enter, until the person says it
        touches. The floor is 10 mm under where the ruler says the paper is (counting how far the arm hangs
        low), then 6 mm under the last touch. screen: the iPad (ipad.Screen). It says when and where it was touched, and
        the page's place and turn are then set from that (paper is laid under the pen by hand instead). It is touched
        at the first point once more at the end: that shows whether it slid, whatever else the arm gets wrong.
        The iPad also says where each goal really put the tip. The joints may see that up to ASKEW mm elsewhere (a length or
        a joint zero that is off): `trim` corrects the goals and `eye` what the encoders should see, both from the iPad."""
        s, got, met, side, table, brush = self.s, [], [], [], [], self.s.soft > 0
        s.forget_paper(); s.save(); goals = []
        most = HOVERS if screen else 2.4
        where, first, n_fit = None, np.array([s.fwd, s.left, s.turn]), len(points)
        if screen:
            ask, where, points = screen.feel(ask), screen.touches, [*points, points[0]]
            where.clear()

        def met_or(stop):
            """Asked 25 times a second on the way down: is the pen at `stop`, or does the iPad feel it already?"""
            n = [0]

            def answer(now):
                n[0] += 1
                return stop is not None and self.height(now) < stop or bool(screen) and n[0] % 3 == 0 and screen.touched()
            return answer

        def lower(xy, a, b, floor, stop=None, phase="touch"):
            """From goal height a to b, at most 1 cm/s, or until the encoders see the pen at `stop`. -> goal height reached"""
            u = draw.ease(max(39, int(np.ceil(1.9 * abs(a - b) / 0.02)))); hs = a + (b - a) * u
            path = np.concatenate([self.over(xy, x, brush, draw.ELBOW_SIDE * (1 - min(1.0, 2 * v)))[0] for x, v in zip(hs, u)])
            return hs[self.follow(geom.raw(path), [phase] * len(path), floor, until=None if b > a or stop is None and not screen else met_or(stop))]       # on the way up the glass is still felt: no reason to stay
        for n, xy in enumerate(points, 1):
            # How far the arm hangs below its goals changes with its reach, so each point starts from the height the
            # encoders saw at the last touch (`met`), plus the hang they see here while the pen still hovers.
            xy = np.array(xy); h = got[0 if n > n_fit else -1] + 1.5 if got else 3.0       # back at the first point its own height is known
            for _ in range(3):
                top = h if brush else h + 1.0                  # come from above: the gears then lean the way they will while lowering
                q, m = self.over(xy, top, brush, draw.ELBOW_SIDE)
                if not m[0] > draw.MARGIN:
                    raise Stop(f"touch point {n} is out of reach")
                if screen:
                    screen.forget()                            # the pen is up: whatever comes from here on is this point's
                self.goto(q[0], f"above touch point {n}", clear=h - 0.5 if got else 2.5)
                if not brush:
                    lower(xy, top, h, h - 0.1, phase="above" if got else "touch")
                low = -self.sag()[2]
                if low > (4.5 if got else most) or low < (-0.5 if brush else -1.0):       # loose gears trail above the goal on the way down
                    raise Stop(f"the pen hangs {low:.1f} cm below its goal: expected 0 to {4.5 if got else most}. Check the pen length and calibration")
                if not (screen and screen.touched()):
                    break
                say("  The glass was met on the way there: once more, 1 cm higher."); self.up(1.5); h += 1.0
            else:
                raise Stop(f"the iPad is touched again and again on the way to point {n}: is something else touching it, or does it lie higher than thought?")
            guess = low + (met[0] if n > n_fit else met[-1] if met else 0.0)
            below = GOAL_FLOOR if screen else draw.FLOOR if got else FIRST_FLOOR / 2 if s.surface else FIRST_FLOOR
            floor = guess - below
            say(f"Point {n} of {len(points)}. The tip should touch about {(h - guess) * 10:.0f} mm lower; it will not go more than {below * 10:.0f} mm past that.")
            # The iPad stops this descent at a touch. A longer way in 0.5 mm steps looks like standing on something: the joints
            # stick first (24 Dec: 22 steps, goal 11 mm down, pen 7 mm, nothing touched).
            target = min(h, guess + (0.4 if got or screen else 1.2))
            target = lower(xy, h, target, floor, (met[0] if n > n_fit else met[-1]) + 0.3 if met else None)
            for _ in range(4):
                if not (screen and screen.touched()):
                    break
                target += 0.6; lower(xy, target - 0.6, target + 1.0, floor, phase="above"); screen.forget()         # met too early to know the height
                target = lower(xy, target + 1.0, target, floor, phase="above")                  # from above again: the gears lean the other way after going up
                low = -self.sag(0.3)[2]                       # the iPad does feel it, and the arm hangs differently now
            else:
                if screen:
                    raise Stop(f"the iPad reports touches at point {n} although the pen was lifted again and again")
            h, base, hang = target, self.loads(), low          # hang: the most the arm hung below its goals since hovering here
            while True:
                a = ask("  Enter = 0.5 mm lower, 1 to 5 = that many mm lower, t = " + ("the tip left a dot" if brush else "it touches") + ", q = stop: ").strip().lower()
                if a == "t":
                    break
                if a == "q":
                    raise Stop("stopped by you")
                if a and a not in "12345":
                    continue
                if screen:
                    d = self.sag(0.0)[2]; hang = max(hang, -d)
                    near = not met or h + d < met[0 if n > n_fit else -1] + GLASS_NEAR       # by the last tap, may it be on the glass at all?
                    if hang + d > (DEAF if near else DEAF_ABOVE):
                        raise Stop(f"the goal went {(hang + d) * 10:.0f} mm further down than the pen, so the pen stands on something, and the iPad reports nothing. Does the iPad feel the stylus? Try it by hand (`ipad.py watch`)")
                    under = met[0 if n > n_fit else -1] - (h + d) if met else 0.0
                    if under > GLASS_FLOOR:
                        raise Stop(f"the encoders see the pen {under * 10:.0f} mm lower than at the last tap, and the iPad reports nothing")
                by = int(a) / 10 if a else STEP
                if h - by < floor:
                    if by > STEP:
                        say("  that would pass the floor: smaller steps"); continue
                    raise Stop("reached the floor without a touch: measure how far the marker sticks out again")
                h -= by
                q, _ = self.over(xy, h, brush)
                self.send(geom.raw(q)[0], floor)
                self.clock.sleep(0.25)
                why = self.hook("touch", self.loads(), base)
                if why:
                    raise Stop(why)
            got.append(h + (STEP / 2 if brush else 0.0))       # it touched somewhere in the last half millimetre
            d = self.sag(0.3)
            side.append(-d); met.append(h + d[2])
            if np.abs(d[:2]).max() > HANGS:
                raise Stop(f"the tip is {np.abs(d[:2]).max():.1f} cm beside its goal ({d[0]:+.1f} forward, {d[1]:+.1f} to the arm's left): more than this arm's sag explains. Check the pen length and that nothing pushes")
            say(f"  touch with the goal at {h * 10:+.1f} mm; the arm hangs {-d[2] * 10:.0f} mm low, {d[0] * 10:+.0f} mm forward, {d[1] * 10:+.0f} mm to its left")
            goals.append(s.to_table(xy)); table.append(goals[-1] + d[:2])               # where the joints say the tip really was
            self.up(1.5)
            if screen:
                self.believe(n, where, table, first)
        if screen:
            slid = np.linalg.norm((np.array(where[-1]) - where[0]) * SIZE * 10 - (np.array(table[-1]) - table[0])[::-1] * 10); sank = (met[-1] - met[0]) * 10       # as the encoders saw it
            say(f"Back at the first point: {slid:.1f} mm beside the first tap, {sank:+.1f} mm in height.")
            if slid > SLID:
                raise Stop(f"the iPad slid {slid:.1f} mm between the first tap and the last, or the stylus did in the jaws: put something non-slip under it and repeat")
            if abs(sank) > SANK:
                raise Stop(f"the first point is now met {abs(sank):.1f} mm {'higher' if sank > 0 else 'lower'}: has the stylus moved in the jaws? If its mark has, tape it tighter, measure it again and repeat; if not, a joint is loose: just repeat")
            where, table, got, side, points = where[:-1], table[:-1], got[:-1], side[:-1], points[:-1]
            old = np.array([s.fwd, s.left, s.turn]); points = np.array(where); left_over = s.found_at(points, table)
            say(f"The iPad lies {abs(s.fwd - old[0]) * 10:.0f} mm {'further out' if s.fwd > old[0] else 'nearer'}, {abs(s.left - old[1]) * 10:.0f} mm more to the arm's {'left' if s.left > old[1] else 'right'} and turned {s.turn - old[2]:+.1f} deg against the setup. Its five points fit within {left_over.max():.1f} mm.")
            real = s.to_table(points); A = np.c_[np.ones(len(points)), points]; shift = np.array(table) - real
            eye = np.linalg.lstsq(A, shift, rcond=None)[0]; uneven = np.linalg.norm(A @ eye - shift, axis=1).max() * 10
            say(f"Evened out over the page, {uneven:.1f} mm of that is left.")
            if left_over.max() > ASKEW or uneven > UNEVEN:
                raise Stop("the five touches do not fit a flat, still iPad: did it slide, or did something else touch it?")
            s.eye = [[round(float(v), 4) for v in eye[:, k]] for k in (0, 1)]
            side = [np.r_[g - w, k[2]] for g, w, k in zip(goals, real, side)]          # wanted: what the iPad felt, not what the joints saw
        A = np.c_[np.ones(len(points)), np.array(points)]
        fit = lambda y: np.linalg.lstsq(A, np.array(y), rcond=None)[0]
        got = np.array(got) + s.surface                       # up to here heights counted from the surface, not the table
        z, side = fit(got), np.array(side)
        off = np.abs(A @ z - got).max()
        s.paper_z = [round(float(v), 4) for v in z]
        s.paper_m = [round(float(v), 4) for v in fit(got - side[:, 2])]     # side is wanted minus measured
        s.trim = [[round(float(v), 4) for v in fit(side[:, k])] for k in (0, 1)] + [[0.0] * 3]
        if screen:                                             # can the arm draw all round the edge, with this sag?
            s.paper_measured = "trial"
            for m in (0.04, 0.08, 0.12, 0.16, 0.2):
                try:
                    for a, b in (((m, m), (1 - m, m)), ((1 - m, m), (1 - m, 1 - m)), ((1 - m, 1 - m), (m, 1 - m)), ((m, 1 - m), (m, m))):
                        draw.plan(np.linspace(a, b, 4), s)
                    say(f"The arm can draw to {m * SIZE * 10:.0f} mm from the page's edge."); break
                except draw.Refused as e:
                    why = e
            else:
                s.forget_paper(); s.save()
                raise Stop(f"the arm cannot draw to the page's edge there ({why}): " + (f"put the middle of the iPad {old[0]:.1f} cm in front of the arm's axis (it is at {s.fwd:.1f}) and repeat" if s.fwd > old[0] + 0.4 else "this arm hangs more than planned for. Stop here: another place for the iPad has to be worked out from these numbers"))
        s.screen = list(screen.shape) if screen else []
        s.paper_measured = time.strftime("%Y-%m-%d %H:%M:%S")
        s.save()
        say(f"Saved. The five touches lie within {off * 10:.1f} mm of a flat plane." + ("  That is a lot: is the sheet flat? Repeat." if off > 0.15 else ""))
        return off

    def believe(self, n, where, table, first):
        """After the iPad's n-th tap: is it a tap of the pen, or of a finger somewhere else?"""
        if len(where) != n:
            raise Stop(f"the iPad reported {len(where)} touches for {n} points: clean its screen and repeat")
        s = Setup(fwd=first[0], left=first[1], turn=first[2])
        if n == 1:
            off = np.linalg.norm(s.to_table(where[0]) - table[0])
            if off > ASTRAY:
                raise Stop(f"the iPad was touched {off:.0f} cm from the pen: a finger on the glass? Or the iPad lies that far off: `ipad.py look` says")
        elif n <= len(TOUCH_AT):
            off = s.found_at(where, table).max()
            if off > ASKEW or abs(s.turn - first[2]) > 10:
                raise Stop(f"tap {n} does not fit the ones before ({off:.0f} mm off, turned {s.turn - first[2]:+.0f} deg): did the iPad slide, or did something else touch it?")

    # -- strokes
    def stroke(self, tr, shot=None, gap=None):
        """Run one planned stroke from the photo pose, then call shot() for the picture. gap: s from the last
        stroke leaving the paper to this one touching it; the arm waits in the photo pose to make it so.
        Returns (what shot() gave, seconds since the last stroke or None)."""
        if np.abs(geom.raw(tr.deg[:1])[0] - self.goal5()).max() > 3:
            self.goto(tr.deg[0], "to the photo pose")
        if tr.mode == "paper" and not (self.s.paper_measured and self.s.paper_measured[:16] >= self.s.pen_measured):
            raise Stop("the paper's height was not measured with this pen: rig.py touch")
        if tr.mode == "paper" and (tr.pressure is not None) != (self.s.soft > 0):
            raise Stop("a brush stroke needs a brush in the jaws, a marker stroke a marker (setup.json: soft)")
        names = list(tr.phase)
        lead = names.index("draw") / draw.RATE
        if gap and self.lifted is not None:
            self.clock.sleep(max(0.0, self.lifted + gap - lead - self.clock.perf_counter()))
        before, self.rows, self.worst_late = self.lifted, [], 0.0; Rig.last = self.rows       # kept for the log if this stroke is stopped
        self.follow(tr.raw, tr.phase, tr.floor, tr=tr)
        began, self.lifted = self.first["draw"], self.first["up"]
        self.clock.sleep(0.3)
        return shot() if shot else None, None if before is None else began - before


def guarded(rig, job, lift=True):
    """Run job(); whatever goes wrong, get the pen off the paper and keep holding. Ctrl+C counts once: pressing it
    again does not cut the lift short. lift=False: only hold (hands at the jaws, or the arm half folded)."""
    stopping = []

    def ctrl_c(*_):
        if not stopping:
            stopping.append(1)
            raise KeyboardInterrupt
    old = signal.signal(signal.SIGINT, ctrl_c)
    try:
        try:
            return job()
        except BaseException as e:  # noqa: BLE001  a lost connection or a bug must not leave the pen on the paper
            stopping.append(1)
            if isinstance(e, SystemExit) and not lift:       # parking says itself what went wrong, and has let go
                raise
            known = isinstance(e, (Stop, RuntimeError, OSError, KeyboardInterrupt, draw.Refused))
            print(f"\nSTOPPED: {str(e) or 'Ctrl+C'}" if known else f"\nSTOPPED by an error in the program: {type(e).__name__}: {e}")
            if lift:
                try:
                    sent = rig.up(2.0)
                except Exception as e2:  # noqa: BLE001
                    sent = False; print(f"(lifting failed: {e2})")
                there = rig.arrived()
                print("Pen lifted 2 cm. " if sent and there else "THE PEN MAY STILL BE ON THE PAPER" + (" (the arm does not answer). " if there is None else ". "), end="")
            print("The arm is HOLDING" + ("" if lift else " where it stopped") + ". Clear the way before the next command.")
            if not known:
                traceback.print_exception(e)
            if isinstance(e, SystemExit):
                raise
            return "stopped"
    finally:
        signal.signal(signal.SIGINT, old)


def connect(s, look_only=False):
    m = gd_arm()
    arm = m.Arm()
    rig = Rig(arm, s)
    if look_only:                      # status: no torque, no goals
        return m, rig
    arm.start()
    arm.check_heat()
    return m, rig


def along(ctrl, tr, rows, s: Setup, n=20):
    """x, y (page) and pressure at brush.curve's n points of the stroke: as planned, and as the encoders saw them."""
    draws = tr.phase == "draw"
    want = tr.want[draws]
    fine = draw.bezier(np.asarray(ctrl)[:, :2], 2001)
    far = lambda p: np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    at = far(fine)[np.linspace(0, 2000, n).astype(int)] / far(fine)[-1]           # share of the length at each point
    g = far(want[:, :2]); g = g / g[-1] + 1e-9 * np.arange(len(g))
    pick = lambda y: np.stack([np.interp(at, g, y[:, k]) for k in range(3)], 1)
    press = tr.pressure[draws] if tr.pressure is not None else np.full(len(want), np.nan)
    planned = pick(np.c_[want[:, :2], press])
    t = np.array([r[0] for r in rows]) if rows else np.zeros(0)
    if len(t) < 4 or not s.paper_measured:
        return planned, np.full((n, 3), np.nan)
    tip = geom.pen_tip(np.array([r[4] for r in rows]), s.pen)[0]
    xy = s.to_page(tip[:, :2])
    h = tip[:, 2] - s.aim(xy, np.zeros(len(xy)))[:, 2]
    seen = np.c_[xy, ((draw.AIR if tr.mode == "air" else 0.0) - h) / s.deep]
    when = (np.where(draws)[0] + TRAIL) / draw.RATE
    return planned, pick(np.stack([np.interp(when, t, seen[:, k]) for k in range(3)], 1))


def as_stroke(path):
    """(n, 3) points at brush.curve's n points -> the 4 control points of the cubic that fits them best."""
    t = np.linspace(0, 1, len(path))[:, None]
    B = np.concatenate([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3], 1)
    return np.linalg.lstsq(B, path, rcond=None)[0]


class Book:
    """Everything a session leaves behind: log.json (after every stroke) and session.npz (what memory_test.py reads:
    cmd, before, after, label, sheet; and besides, planned and measured (N, 20, 3) paths, the gap in s, and
    cmd_measured (N, 4, 3), the cubic nearest to `measured`, about 0.3 mm of depth off it)."""

    def __init__(self, out, s, info):
        self.out, self.head = out, dict(info, setup=vars(s).copy(), rate_hz=draw.RATE)
        self.strokes, self.arrays = [], []

    def add(self, meta, ctrl, tr, rig, since, before, after, photo, hot):
        planned, seen = along(ctrl, tr, rig.rows, rig.s)
        k = len(self.strokes)
        col = lambda i: [r[i] for r in rig.rows]
        self.strokes.append(dict(order=k, label=meta.get("label", f"S{k}"), sheet=meta.get("sheet", 1), **{a: b for a, b in meta.items() if a not in ("label", "sheet", "order")},
                                 command=np.asarray(ctrl, float).round(6).tolist(), mode=tr.mode, seconds_since_previous=None if since is None else round(since, 3),
                                 photo=photo, hottest_motor_c=hot, loop_late_s=round(rig.worst_late, 3), planned_xyp=planned.round(4).tolist(), measured_xyp=[[None if np.isnan(v) else round(float(v), 4) for v in p] for p in seen],
                                 t=col(0), phase=col(1), planned_deg=col(2), sent_deg=col(3), measured_deg=col(4), load=col(5)))
        if after is not None:
            self.arrays.append((np.asarray(ctrl, float), before, after, planned, seen, np.nan if since is None else since))
        self.save(pictures=False)

    def save(self, pictures=True):
        (self.out / "log.json").write_text(json.dumps(dict(self.head, strokes=self.strokes, last_rows=Rig.last)))
        if pictures and self.arrays:
            c, b, f, p, m, g = zip(*self.arrays)
            st = self.strokes[:len(c)]
            np.savez(self.out / "session.npz", cmd=np.array(c, float), before=np.array(b, np.float32), after=np.array(f, np.float32),
                     label=np.array([x["label"] for x in st], dtype="<U12"), sheet=np.array([x["sheet"] for x in st], int),
                     cmd_measured=np.array([as_stroke(x) for x in m]), planned=np.array(p), measured=np.array(m), gap=np.array(g, float))


def session(rig, trajs, ctrls, metas, info, book, cam=None, ask=input, say=print):
    """Draw the strokes in order, sheet by sheet, with a picture before and after each."""
    s, brush = rig.s, trajs[0].pressure is not None
    paper = trajs[0].mode == "paper"
    lead = [list(t.phase).index("draw") / draw.RATE for t in trajs]
    tail = [(len(t.phase) - list(t.phase).index("up")) / draw.RATE for t in trajs]
    gap = info.get("gap_s") if paper else None
    if gap and max(tail) + max(lead) + 0.3 + (SPARE if cam else 0) > gap:
        raise Stop(f"{gap} s between strokes is too short: the longest way needs {max(tail) + max(lead) + 0.3 + SPARE:.1f} s")
    rig.goto(trajs[0].deg[0], "to the photo pose")
    sheet, page = None, None
    screen = hasattr(cam, "clear")                       # the iPad: a clean page needs nobody
    for i, (tr, c, meta) in enumerate(zip(trajs, ctrls, metas)):
        new = meta.get("sheet", 1) != sheet
        if new:
            sheet = meta.get("sheet", 1)
            first = None
            scrap = brush and not info.get("is_priming")
            if screen:
                cam.clear(info.get("name") or "drawing")       # without a name the page takes the arm for a person and lets anyone erase
            elif paper and ("sheet" in meta or brush):
                left = " ".join(str(v) for v in dict.fromkeys(m.get("sheet", 1) for m in metas[i:]))
                put = "Scrap paper" if info.get("is_priming") else f"SHEET {sheet}: clean sheet against the strips, taped flat"
                put += (", scrap paper over the drawing area (tags free)" if scrap else "") + (", brush uncapped" if brush else "")
                if ask(f"{put}. Hands away, then Enter" + (f" (stop = finish here, go on later with --sheet {left})" if "sheet" in meta else "") + ": ").strip().lower() == "stop":
                    say("Stopped between sheets. Holding in the photo pose." + (" Cap the brush." if brush else "")); return
            if paper and scrap:
                for p in draw.prime():
                    rig.stroke(draw.plan(p, s, "paper"), gap=gap)
                if cam:                                      # the same three strokes every time: how alike is the ink?
                    cam.page(book.out / f"sheet{sheet}_priming.png")
                ask("Take the scrap paper away without touching the brush. Hands away, then Enter: ")
                first = SCRAP_GAP
            if cam:
                rig.clock.sleep(0.5); page, note = cam.page(book.out / f"sheet{sheet}_blank.png"); say("blank page:", note)
        rig.arm.check_heat()
        name = f"{i + 1:02d}_{meta.get('label', 'stroke')}.png"
        had = len(cam.strokes()) if screen and paper else 0
        got, since = rig.stroke(tr, (lambda: cam.page(book.out / name)) if cam else None, gap=(first if new else gap))
        want, long, ink = draw.bezier(np.asarray(c)[:, :2], 200), lambda p: float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum()), 1.0
        for _ in range(AGAIN if screen and paper else 0):              # the pencil hops as it lands, and sometimes the iPad feels nothing after that
            ink = sum(map(long, cam.strokes()[had:]))
            if ink > 0.5 * long(want):
                break
            say(f"stroke {i + 1}/{len(trajs)}: hardly any ink on the iPad, once more"); got, _ = rig.stroke(tr, lambda: cam.page(book.out / name)); ink = sum(map(long, cam.strokes()[had:]))
        if not i and ink < 0.1 * long(want):
            raise Stop("the iPad does not feel the pencil: has it gone to sleep? Tap it on the glass, or switch it on")
        after, note = got or (None, "")
        hot = rig.arm.temps()
        book.add(meta, c, tr, rig, since, page, after, name if cam else None, max(hot.values()))
        page = after
        say(f"stroke {i + 1}/{len(trajs)} {meta.get('label', '')}: {'' if since is None else f'{since:.1f} s after the last, '}hottest motor {max(hot.values())} C ({max(hot, key=hot.get)}); {note}"
            + (f"  LOOP LATE by {rig.worst_late * 1000:.0f} ms" if rig.worst_late > 0.04 else ""))
        if i + 1 == len(trajs) or metas[i + 1].get("sheet", 1) != sheet:
            book.save()
    say("Done. Holding in the photo pose." + (" Cap the brush." if brush else ""))


def run(trajs, s: Setup, a, ctrls, metas, info):
    """draw.py air / paper."""
    if not getattr(a, "i_may_move_the_arm", False):
        sys.exit("Needs --i-may-move-the-arm.")
    if not s.pen_measured:
        sys.exit("The pen was never measured: `page.py --pen CM --save` first (cm from the closed fingertips to the writing tip).")
    if a.mode == "paper" and not (s.paper_measured and s.paper_measured[:16] >= s.pen_measured):
        sys.exit("The paper's height was not measured with this pen: `rig.py touch` first.")
    if a.mode == "paper" and (trajs[0].pressure is not None) != (s.soft > 0):
        sys.exit("These are brush strokes, and setup.json says a marker is in the jaws (`page.py --soft CM --save`)." if s.soft == 0
                 else "These are marker strokes, and setup.json says a brush is in the jaws (`page.py --soft 0 --save`).")
    out = Path(a.out) / time.strftime("%m%d_%H%M%S"); out.mkdir(parents=True)
    cam = None
    if a.ipad:
        from ipad import Screen
        if s.soft > 0:
            sys.exit("No ink on the iPad: setup.json says a brush is in the jaws.")
        cam = Screen(); cam.clear(info.get("name") or "drawing")                    # before the arm wakes up: is the page there at all?
        if cam.shape != s.screen and a.mode == "paper":
            sys.exit(f"The iPad's page was {s.screen} points when it was touched and is {cam.shape} now, so it lies elsewhere on the glass: `rig.py touch --ipad` again.")
    elif not a.no_photo:
        from photo import Camera
        cam = Camera(scale=a.bar / 100)
    _, rig = connect(s)
    rig.hold = not a.no_hold
    if getattr(a, "steady", False):
        import steady
        rig.steady = steady.numbers()
    book = Book(out, s, dict(info, mode=a.mode, hold=rig.hold, steady=None if rig.steady is None else rig.steady.tolist()))
    try:
        guarded(rig, lambda: session(rig, trajs, ctrls, metas, info, book, cam))
    finally:
        try:
            book.save()
        finally:
            rig.arm.bus.disconnect(disable_torque=False)
            if cam:
                cam.close()
    print(f"Pictures, log.json{' and session.npz' if book.arrays else ''}: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["handoff", "grip", "point", "touch", "photo-pose", "release", "park", "upright", "fold", "status"])
    ap.add_argument("what", nargs="?", help="for point: P1 or P2")
    ap.add_argument("--ipad", action="store_true", help="touch: the iPad says when and where it was touched")
    ap.add_argument("--i-may-move-the-arm", action="store_true")
    a = ap.parse_args()
    if not a.i_may_move_the_arm:
        sys.exit(f"`{a.cmd}` opens the arm's port. It needs --i-may-move-the-arm, and Felix's go-ahead. Nothing was opened.")
    s = Setup.load()
    if a.cmd in ("point", "touch", "photo-pose") and not s.pen_measured:
        sys.exit("The marker was never measured: `page.py --pen CM --save` first.")
    if a.cmd in ("point", "touch") and a.ipad != (s.surface > 0):
        sys.exit("setup.json says the page lies " + ("on the iPad: " + ("add --ipad." if a.cmd == "touch" else "`ipad.py look` places that, not `point`.") if s.surface else "on the table: `page.py --ipad --pen CM --save` for the iPad."))
    screen = None
    if a.ipad:
        from ipad import Screen
        screen = Screen(); screen.clear("touch points")
    m, rig = connect(s, look_only=a.cmd == "status")
    if a.cmd == "status":
        m.describe(rig.arm); rig.arm.bus.disconnect(disable_torque=False)
        return
    lo, hi = geom.kin.CALIB["gripper"]["range_min"], geom.kin.CALIB["gripper"]["range_max"]

    def job():
        if a.cmd == "handoff":
            f, l, h, p = m.HANDOFF
            rig.pen = bool(s.pen_measured)
            rig.goto(np.r_[geom.kin.solve(f, l, h, p), geom.ROLL], "to the handoff pose")
            print("Level, facing the camera. `grip` when the marker is in, `release` to let it go.")
        elif a.cmd == "grip":
            s.forget_paper(); s.pen_measured = ""; s.save()        # whatever is held now sticks out differently
            print("Jaws met the marker at %d, holding at %d." % rig.arm.grip_until_contact(30))
            print("Its length and the paper's height count as unknown now: `page.py --pen CM --save`, then `rig.py touch`.")
        elif a.cmd == "release":
            s.forget_paper(); s.pen_measured = ""; s.save()
            rig.arm.gripper_to(round(lo + m.GRIP_OPEN * (hi - lo))); print("Jaws open.")
        elif a.cmd == "photo-pose":
            rig.goto(draw.photo_pose(s), "to the photo pose")
        elif a.cmd == "touch":
            if a.ipad:
                import ipad
                rig.touch(screen=screen); print(ipad.remember(rig.s))
            else:
                rig.touch()
            rig.goto(draw.photo_pose(s), "to the photo pose")
        elif a.cmd == "point":
            point(rig, a.what)
        elif a.cmd == "upright":
            rig.pen = bool(s.pen_measured)
            rig.goto(np.array(UPRIGHT), "upright"); print("Upright, holding, the marker still in.")
        elif a.cmd == "fold":
            fold(rig); print("Folded, motors off, the marker still in.")
        elif a.cmd == "park":
            if input("Is the marker OUT of the jaws? (yes/no) ").strip().lower() != "yes":
                raise Stop("take the marker out first: `handoff`, `release`")
            rig.arm.park()
    try:
        guarded(rig, job, lift=a.cmd not in NO_LIFT)
    finally:
        rig.arm.bus.disconnect(disable_torque=False)
        if screen:
            screen.close()


def fold(rig):
    """From `upright` (or half folded) back onto the arm's own stops, jaws untouched, then the motors off. The elbow goes as far as it may: at the 75 deg
    of configs/rest_pose.json the forearm stayed hanging in the air with the motors off, and the marker pointed further back."""
    a = geom.unraw(rig.goal5())
    if abs(a[0]) > 3 or a[1] > -93 or a[2] < 69 or a[3] > -67:
        raise Stop("`upright` first")
    end = np.r_[0.0, geom.LIM[1, 0], geom.LIM[2, 1], geom.LIM[3, 0], a[4]]
    path = draw.travel(a, end, limit=20.0)
    rig.follow(geom.raw(path), ["fold"] * len(path), 10.0, watch=False)
    if not rig.arrived():
        raise Stop("the arm is not where it should be: still holding")
    rig.arm.bus.disable_torque(num_retry=3)


def point(rig, name):
    """Pen tip 1 cm above a printed cross, sag trimmed out with the encoders."""
    from photo import CROSSES, PAGE_MM
    if name not in CROSSES:
        raise Stop("point needs P1 or P2")
    xy = np.array(CROSSES[name]) / PAGE_MM + 0.5
    want = np.r_[rig.s.to_table(xy), 1.0]
    q, m = geom.solve(np.r_[want[:2], 3.0], rig.s.tilt_at(3.0), rig.s.pen)
    if not m[0] > draw.MARGIN:
        raise Stop(f"{name} is out of reach")
    rig.goto(q[0], f"above {name}")
    add = np.zeros(3)
    for _ in range(4):                            # aim past by the measured miss, as hand_video/point.py does
        miss = rig.sag() + add                    # measured minus wanted
        if np.abs(miss).max() < 0.1 and _ > 1:
            break
        add = np.clip(add - miss, -2.5, 2.5)
        q, m = geom.solve(want + add, rig.s.tilt_at(1.0), rig.s.pen)
        if not m[0] > 0:
            raise Stop("trimming ran out of reach")
        path = draw.travel(geom.unraw(rig.goal5()), q[0], limit=10.0)
        rig.follow(geom.raw(path), ["trim"] * len(path), 0.0)
    print(f"The tip is 1 cm above where {name} belongs (within {np.abs(rig.sag(0.2) + add).max() * 10:.0f} mm). Slide the sheet under it.")


if __name__ == "__main__":
    main()
