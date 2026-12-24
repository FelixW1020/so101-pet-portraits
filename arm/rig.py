"""Everything that really moves the arm. Nothing here runs without --i-may-move-the-arm.

    source ~/so101/config.sh
    $PY rig.py handoff --i-may-move-the-arm     # jaws open, level, facing the camera: put the marker in
    $PY rig.py grip    ...                      # close on the marker
    $PY rig.py point P1 ...  /  point P2        # hold the tip 1 cm above a cross, to slide the sheet under it
    $PY rig.py touch   ...                      # find the paper's height at five points, Enter by Enter
    $PY rig.py photo-pose ...                   # out of the camera's way
    $PY rig.py release ...                      # open the jaws (hold the marker)
    $PY rig.py park    ...                      # fold up and switch the motors off (marker out first)

draw.py's `air` and `paper` call run() below. The motor driver, the unfolding and the grip are the
Geometry Dash project's arm.py (tested on this arm), imported and not changed.

Safety, in the order it acts:
  1. draw.plan refuses a stroke before anything moves (reach, speed, floor).
  2. Rig.send, the only place that writes joint goals, works out where the rounded goals put the pen and
     refuses any below the floor: 6 mm under the last first touch on paper, 2 cm above it in air mode.
  3. While moving: a joint more than BEHIND off its goal (looked at 10 times a second), or a jump in load
     (25 times a second on the way down, 10 while drawing), stops it.
  4. After any stop, and after Ctrl+C, the pen is lifted 2 cm straight up and the arm holds.
Not caught: a light push. On 21 Dec 4 mm of pressing did not show in the loads. The floor is what protects.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import draw  # noqa: E402
import geom  # noqa: E402
from page import Setup  # noqa: E402

ARM = geom.kin.ARM
BEHIND = 110            # motor units (9.7 deg). At rest the elbow alone sits up to 5 deg off its goal
LOAD_TOUCH = 60         # 0.1 % units: load jump that stops a slow touch-down (free-air noise is +/-26)
LOAD_STROKE = 120       # the same while drawing, where the loads also follow the pose. NOT tested
STEP = 0.05             # cm per Enter in `touch`
FIRST_FLOOR = 1.0       # cm past the expected touch that the very first point may go: only a ruler says where it is
TOUCH_AT = [(0.1, 0.1), (0.9, 0.1), (0.5, 0.5), (0.1, 0.9), (0.9, 0.9)]


class Stop(RuntimeError):
    pass


def load_stop(phase, loads, base):
    """The load-stop hook: given the phase, the loads now and at the start of the descent (0.1 % units,
    lift, elbow, wrist), return why to stop, or None. Replace Rig.hook to change it."""
    if base is None or phase not in ("down", "draw", "touch"):
        return None
    d = np.array(loads) - np.array(base)
    lim = LOAD_TOUCH if phase == "touch" else LOAD_STROKE
    if np.abs(d).max() > lim:
        return f"load on {ARM[1 + int(np.abs(d).argmax())]} changed by {d[np.abs(d).argmax()] / 10:+.0f} %: pushing on something?"
    return None


def gd_arm():
    spec = importlib.util.spec_from_file_location("gd_arm", HERE.parents[1] / "geometry_dash" / "arm.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


class Rig:
    def __init__(self, arm, s: Setup, clock=time):
        self.arm, self.s, self.clock, self.hook = arm, s, clock, load_stop
        self.pen = True         # is a marker in the jaws?
        self.log = []           # (seconds, phase, goals, measured) ten times a second

    # -- reading
    def goal5(self):
        return np.array([self.arm.goal[j] for j in ARM])

    def now5(self):
        r = self.arm.raw()
        return np.array([r[j] for j in ARM])

    def height(self, raw5):
        """cm of the pen tip above the paper for motor units (goals: above the first-touch goal)."""
        s = self.s
        tip = geom.pen_tip(geom.unraw(raw5)[None], s.pen if self.pen else (0, 0, 0))[0]
        return float(tip[0, 2] - s.plane(s.to_page(tip[:, :2]))[0])

    def loads(self):
        l = self.arm.bus.sync_read("Present_Load", normalize=False, num_retry=2)
        return [int(l[j]) for j in ARM[1:4]]

    # -- the only writer of joint goals
    def send(self, raw5, floor):
        h = self.height(raw5)
        if h < floor - 1e-6 and h < self.height(self.goal5()) - 1e-6:       # moving up from below is allowed
            raise Stop(f"a goal {h:.2f} cm from the paper is below the floor ({floor:.2f} cm): not sent")
        self.arm.goal.update({j: int(v) for j, v in zip(ARM, raw5)})
        try:
            self.arm.bus.sync_write("Goal_Position", self.arm.goal, normalize=False)
        except Exception:  # noqa: BLE001  one dropped packet is fine; the next one catches up
            pass

    def follow(self, raw, phase, floor, watch=True):
        """Send goals at draw.RATE. Stops with Stop."""
        t0, base, hits = self.clock.perf_counter(), None, 0
        for k, g in enumerate(raw):
            self.send(g, floor)
            if k % 5 == 4:
                now = self.now5()
                self.log.append((round(self.clock.perf_counter() - t0, 3), str(phase[k]), [int(v) for v in g], [int(v) for v in now]))
                off = now - g
                if np.abs(off[:4]).max() > BEHIND:
                    j = int(np.abs(off[:4]).argmax())
                    self.arm.goal[ARM[j]] = int(now[j])            # stop pushing with that joint
                    self.arm.bus.sync_write("Goal_Position", self.arm.goal, normalize=False, num_retry=3)
                    raise Stop(f"{ARM[j]} is {off[j] / geom.kin.K:+.0f} deg off its goal ({phase[k]}): something in the way?")
            if watch and (phase[k] == "down" and k % 2 or phase[k] in ("draw", "touch") and k % 5 == 4):
                l = self.loads()                                   # 25 times a second on the way down
                if base is None and phase[k] != "draw":
                    base = l
                why = self.hook(str(phase[k]), l, base)
                hits = hits + 1 if why else 0
                if hits >= 2:
                    raise Stop(why)
            self.clock.sleep(max(0.0, t0 + (k + 1) / draw.RATE - self.clock.perf_counter()))

    def up(self, cm=2.0):
        """Straight up from the present goal, no questions asked (used after a stop)."""
        q = geom.unraw(self.goal5())
        tip, tilt = geom.pen_tip(q[None], self.s.pen if self.pen else (0, 0, 0))
        n = int(0.8 * draw.RATE)
        z = draw.ease(n)[1:, None] * [0, 0, cm]
        for lean in (0.0, self.s.lean, 2 * self.s.lean):
            path, m = geom.solve(tip + z, tilt[0] - lean * z[:, 2], self.s.pen if self.pen else (0, 0, 0))
            if (m > 0).all() and np.abs(path[0] - q)[:4].max() < 3:
                self.follow(geom.raw(path), ["lift"] * n, -99, watch=False)
                return True
        return False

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
    def touch(self, ask=input, points=TOUCH_AT, say=print):
        """At each point: 3 cm above, then down STEP at a time, once per Enter, until the person says it
        touches. The floor is 10 mm under where the ruler says the paper is (counting how far the arm hangs
        low), then 6 mm under the last touch."""
        s, got, side = self.s, [], []
        s.paper_z, s.paper_measured, s.trim = [0.0] * 3, "", Setup().trim
        guess = None
        for n, xy in enumerate(points, 1):
            xy = np.array(xy)
            h = 3.0 if guess is None else guess + 1.0
            q, m = s.joints(xy, h, trim=False)
            if not m[0] > draw.MARGIN:
                raise Stop(f"touch point {n} is out of reach")
            self.goto(q[0], f"above touch point {n}", clear=2.5 if guess is None else guess + 0.7)
            if guess is None:
                low = -self.sag()[2]
                if low > 2.4 or low < -0.5:
                    raise Stop(f"the pen hangs {low:.1f} cm below its goal: expected 0 to 2.4. Check the pen length and calibration")
                guess = low
            below = draw.FLOOR if got else FIRST_FLOOR
            floor = guess - below
            say(f"Point {n} of {len(points)}. The tip should touch about {(h - guess) * 10:.0f} mm lower; it will not go more than {below * 10:.0f} mm past that.")
            top, target = h, min(h, guess + (0.4 if got else 1.2))
            path, _ = s.joints(np.repeat(xy[None], 40, 0), top + (target - top) * draw.ease(39), trim=False)
            self.follow(geom.raw(path), ["touch"] * 40, floor)
            h, base = target, self.loads()
            while True:
                a = ask("  Enter = 0.5 mm lower, 1 to 5 = that many mm lower, t = it touches, q = stop: ").strip().lower()
                if a == "t":
                    break
                if a == "q":
                    raise Stop("stopped by you")
                if a and a not in "12345":
                    continue
                by = int(a) / 10 if a else STEP
                if h - by < floor:
                    if by > STEP:
                        say("  that would pass the floor: smaller steps"); continue
                    raise Stop("reached the floor without a touch: measure how far the marker sticks out again")
                h -= by
                q, _ = s.joints(xy, h, trim=False)
                self.send(geom.raw(q)[0], floor)
                self.clock.sleep(0.25)
                why = self.hook("touch", self.loads(), base)
                if why:
                    raise Stop(why)
            got.append(h)
            d = self.sag(0.3)
            side.append(-d)
            say(f"  touch with the goal at {h * 10:+.1f} mm; the arm hangs {-d[2] * 10:.0f} mm low, {d[0] * 10:+.0f} mm forward, {d[1] * 10:+.0f} mm to its left")
            self.up(1.5)
            guess = h
        A = np.c_[np.ones(len(points)), np.array(points)]
        fit = lambda y: np.linalg.lstsq(A, np.array(y), rcond=None)[0]
        z, side = fit(got), np.array(side)
        off = np.abs(A @ z - got).max()
        s.paper_z = [round(float(v), 4) for v in z]
        s.trim = [[round(float(v), 4) for v in fit(side[:, k])] for k in (0, 1)] + [[0.0] * 3]
        if np.abs(side[:, :2]).max() > 2.0:
            raise Stop(f"the arm hangs {np.abs(side[:, :2]).max():.1f} cm to one side: something is wrong, nothing saved")
        s.paper_measured = time.strftime("%Y-%m-%d %H:%M:%S")
        s.save()
        say(f"Saved. The five touches lie within {off * 10:.1f} mm of a flat plane." + ("  That is a lot: is the sheet flat? Repeat." if off > 0.15 else ""))
        return off

    # -- strokes
    def stroke(self, tr, shot=None):
        """Run one planned stroke from the photo pose, then call shot() for the picture."""
        if np.abs(geom.raw(tr.deg[:1])[0] - self.goal5()).max() > 3:
            self.goto(tr.deg[0], "to the photo pose")
        if tr.mode == "paper" and not self.s.paper_measured:
            raise Stop("the paper's height was never measured: rig.py touch")
        self.follow(tr.raw, tr.phase, tr.floor)
        self.clock.sleep(0.3)
        return shot() if shot else None


def guarded(rig, job):
    """Run job(); whatever goes wrong, get the pen off the paper and keep holding."""
    try:
        return job()
    except (Stop, RuntimeError, KeyboardInterrupt, draw.Refused) as e:
        print(f"\nSTOPPED: {str(e) or 'Ctrl+C'}")
        try:
            ok = rig.up(2.0)
        except Exception as e2:  # noqa: BLE001
            ok = False; print(f"(lifting failed: {e2})")
        print("Pen lifted 2 cm. " if ok else "THE PEN MAY STILL BE ON THE PAPER. ", "The arm is HOLDING. Clear the way before the next command.")
        return "stopped"


def connect(s, look_only=False):
    m = gd_arm()
    arm = m.Arm()
    rig = Rig(arm, s)
    if look_only:                      # status: no torque, no goals
        return m, rig
    arm.start()
    arm.check_heat()
    return m, rig


def run(trajs, s: Setup, a):
    """draw.py air / paper."""
    if not getattr(a, "i_may_move_the_arm", False):
        sys.exit("Needs --i-may-move-the-arm.")
    if not s.pen_measured:
        sys.exit("The marker was never measured: `page.py --pen CM --save` first (cm from the closed fingertips to the writing tip).")
    if a.mode == "paper" and not s.paper_measured:
        sys.exit("The paper's height was never measured: `rig.py touch` first.")
    out = Path(a.out) / time.strftime("%m%d_%H%M%S"); out.mkdir(parents=True)
    cam = None
    if not a.no_photo:
        from photo import Camera
        cam = Camera(scale=a.bar / 100)
    _, rig = connect(s)
    np.save(out / "goals.npy", np.array([[t.want[t.phase == "draw"][k] for k in (0, -1)] for t in trajs]))

    def job():
        rig.goto(trajs[0].deg[0], "to the photo pose")
        if cam:
            rig.clock.sleep(0.5); print("blank page:", cam.page(out / "00.png")[1])
        for i, tr in enumerate(trajs, 1):
            rig.arm.check_heat()
            info = rig.stroke(tr, (lambda i=i: cam.page(out / f"{i:02d}.png")[1]) if cam else None)
            hot = rig.arm.temps()
            print(f"stroke {i}/{len(trajs)}: {tr.stats['seconds']:.1f} s; hottest motor {max(hot.values())} C ({max(hot, key=hot.get)}); {info or ''}")
        print("Done. Holding in the photo pose.")
    try:
        guarded(rig, job)
    finally:
        (out / "log.json").write_text(json.dumps(rig.log))
        rig.arm.bus.disconnect(disable_torque=False)
        if cam:
            cam.close()
    print(f"Pictures and log: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["handoff", "grip", "point", "touch", "photo-pose", "release", "park", "status"])
    ap.add_argument("what", nargs="?", help="for point: P1 or P2")
    ap.add_argument("--i-may-move-the-arm", action="store_true")
    a = ap.parse_args()
    if not a.i_may_move_the_arm:
        sys.exit(f"`{a.cmd}` opens the arm's port. It needs --i-may-move-the-arm, and Felix's go-ahead. Nothing was opened.")
    s = Setup.load()
    if a.cmd in ("point", "touch", "photo-pose") and not s.pen_measured:
        sys.exit("The marker was never measured: `page.py --pen CM --save` first.")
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
            print("Jaws met the marker at %d, holding at %d." % rig.arm.grip_until_contact(30))
        elif a.cmd == "release":
            rig.arm.gripper_to(round(lo + m.GRIP_OPEN * (hi - lo))); print("Jaws open.")
        elif a.cmd == "photo-pose":
            rig.goto(draw.photo_pose(s), "to the photo pose")
        elif a.cmd == "touch":
            rig.touch()
            rig.goto(draw.photo_pose(s), "to the photo pose")
        elif a.cmd == "point":
            point(rig, a.what)
        elif a.cmd == "park":
            if input("Is the marker OUT of the jaws? (yes/no) ").strip().lower() != "yes":
                raise Stop("take the marker out first: `handoff`, `release`")
            rig.arm.park()
    try:
        guarded(rig, job)
    finally:
        rig.arm.bus.disconnect(disable_torque=False)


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
