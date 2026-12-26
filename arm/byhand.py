"""Where the iPad lies and how far the stylus sticks out, from a person guiding the arm by hand. No camera, no ruler.

    $PY byhand.py --i-may-move-the-arm     # the arm must be HELD before this: four motors go off after a countdown
    $PY byhand.py test                     # with a made-up arm, iPad and person

The iPad shows a ring; the person puts the stylus on it, holds it still for a second and lifts it, eight times. Each touch
gives the joint angles and the place on the glass. From all of them comes what fits best: pen length, the iPad's place and
turn, and its height. The jaws and the wrist roll keep holding, so the stylus stays gripped. At the end, and after any
error or Ctrl+C, the motors come back on where the arm is, without a jump.
Good to a few mm (gear play, and an arm held by hand hangs differently). `rig.py touch --ipad` then measures exactly.
"""
from __future__ import annotations

import sys
import time

import numpy as np
from scipy.optimize import least_squares

sys.dont_write_bytecode = True
import geom  # noqa: E402
import ipad  # noqa: E402
from page import SIZE, Setup, check  # noqa: E402

FREE = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]
RINGS = [((.5, .5), "touch the ring, hold still, lift"), ((.15, .15), "the ring"), ((.85, .15), "the ring"), ((.85, .85), "the ring"), ((.15, .85), "the ring"),
         ((.5, .5), "the middle, a bit more upright if it goes"), ((.5, .5), "the middle, stylus leaning flatter"), ((.5, .2), "the ring, any angle")]
NEAR, STILL_S = 0.25, 0.4      # page fractions a touch may lie from its ring; s it must last
NUDGE = 1.0                    # deg the base must be pushed aside to show that somebody holds the arm
LEANS = 15.0                   # deg the pen angles must differ, or length and place cannot be told apart
#       pen out, side, up  | height, slopes over the page | fwd, left, turn(deg)
EXPECT = np.array([9.0, 0, 0, 0.7, 0, 0, ipad.FWD, 0, 0]); LOOSE = np.array([4.0, 0.4, 0.4, 0.8, 0.3, 0.3, 8.0, 8.0, 30.0])


def setup_from(v, base=None):
    s = base or Setup(); s.pen = [round(float(x), 3) for x in v[:3]]; s.fwd, s.left, s.turn = (round(float(x), 3) for x in v[6:])
    return s


def fit(touches):
    """touches: [(joint degrees (n, 5), page points (n, 2))] -> numbers in EXPECT's order, their uncertainty, mm each touch is off"""
    q, xy = np.concatenate([a for a, _ in touches]), np.concatenate([b for _, b in touches])
    w = np.concatenate([np.full(len(a), 1 / np.sqrt(len(a))) for a, _ in touches])

    def miss(v):
        tip = geom.pen_tip(q, v[:3])[0]; fl = setup_from_raw(v, xy)
        return np.c_[tip[:, :2] - fl, tip[:, 2] - (v[3] + (xy - 0.5) @ v[4:6])]
    cost = lambda v: np.r_[(miss(v) * w[:, None] / 0.15).ravel(), (v - EXPECT) / LOOSE]
    r = least_squares(cost, EXPECT, x_scale=LOOSE, loss="soft_l1")
    sd = np.sqrt(np.diag(np.linalg.pinv(r.jac.T @ r.jac)))
    each = np.linalg.norm(miss(r.x), axis=1) * 10; at = np.cumsum([0] + [len(a) for a, _ in touches])
    return r.x, sd, np.array([np.median(each[i:j]) for i, j in zip(at, at[1:])])


def setup_from_raw(v, xy):
    c, s = np.cos(np.deg2rad(v[8])), np.sin(np.deg2rad(v[8])); a, b = xy[:, 1] - 0.5, xy[:, 0] - 0.5
    return np.c_[v[6] + SIZE * (c * a - s * b), v[7] + SIZE * (s * a + c * b)]


def one_touch(e, down_at, log):
    """The iPad's finished stroke `e` and the joint readings [(ms, degrees)] -> (joints, points) while it was held, or why not."""
    p = np.array([[k[0], k[1], k[4]] for k in e["points"]], float); shift = down_at - p[0, 2]                      # iPad clock -> Mac clock
    a, b = down_at + 120, e["recv"] - 120
    t = np.array([k for k, _ in log]); pick = np.flatnonzero((t > a) & (t < b))
    if b - a < STILL_S * 1000 or len(pick) < 4:
        return "a little longer, please"
    pick = pick[np.linspace(0, len(pick) - 1, min(12, len(pick))).astype(int)]
    return np.array([log[i][1] for i in pick]), np.c_[[np.interp(t[pick], p[:, 2] + shift, p[:, k]) for k in (0, 1)]].T


def collect(raw, scr, tell, clock=time, limit=420):
    """Shows the rings one after the other -> the touches. raw(): joint degrees now."""
    touches, log, since, down, t0 = [], [], scr.next, None, clock.time()
    k, extra = 0, ""
    while k < len(RINGS):
        ring, words = RINGS[k]; tell(f"{k + 1} of {len(RINGS)}: {words}" + (f" ({extra})" if extra else ""), ring); extra = ""
        while True:
            if clock.time() - t0 > limit:
                raise RuntimeError(f"only {k} of {len(RINGS)} touches in {limit // 60} minutes: does the iPad feel the stylus?")
            log.append((clock.time() * 1000, raw())); log = log[-1500:]
            got = None
            for e in scr.events(since):
                since = e["n"] + 1
                if e["type"] == "down":
                    down = e["recv"]
                elif e["type"] == "stroke" and down is not None:
                    got = e
            if got:
                r = one_touch(got, down, log); down = None
                if isinstance(r, str):
                    extra = r
                elif np.abs(np.median(r[1], 0) - ring).max() > NEAR:
                    extra = "that was beside the ring"
                else:
                    touches.append(r); k += 1
                break
            clock.sleep(0.02)
    return touches


def judge(touches, say=print):
    """-> Setup numbers, or an error that says what to do."""
    v, sd, off = fit(touches); lean = np.array([geom.pen_tip(q)[1].mean() for q, _ in touches])
    say("each touch off by " + ", ".join(f"{x:.1f}" for x in off) + " mm; pen angles " + ", ".join(f"{x:.0f}" for x in lean) + " deg")
    say(f"stylus {v[0]:.1f} cm past the fingertips (+/- {sd[0]:.1f}), {v[1]:+.1f} to the arm's left, {v[2]:+.1f} up; glass {v[3]:.1f} cm above the table (+/- {sd[3]:.1f}); "
        f"page {v[6]:.1f} cm in front, {v[7]:+.1f} to the left, turned {v[8]:+.1f} deg")
    if np.median(off) > 5 or off.max() > 15:
        raise RuntimeError("the touches do not fit one flat, still iPad: did it slide, or the stylus in the jaws, or did a hand touch the glass?")
    if np.ptp(lean) < LEANS:
        say(f"The pen angles differ by only {np.ptp(lean):.0f} deg, so the length is less sure; for drawing at about the same angle that does not matter.")
    if not -0.2 < v[3] < 2.0:                          # joint zeros 1 deg off move it by 5 mm
        raise RuntimeError(f"the glass seems to lie {v[3]:.1f} cm above the table: not believable")
    return v


def main():
    if "--i-may-move-the-arm" not in sys.argv:
        raise SystemExit("Switches motors off and on. Needs --i-may-move-the-arm, Felix's go-ahead and his hands on the arm. Nothing was opened.")
    import rig
    scr = ipad.Screen(); scr.clear("touch by hand"); m = rig.gd_arm(); arm = m.Arm(); off = False
    kin = geom.kin

    def tell(note, ring=None):
        print(note, flush=True); scr._get("/state", dict(note=note, ring=ring))
    raw = lambda: np.array(kin.to_deg(arm.bus.sync_read("Present_Position", normalize=False, num_retry=3))[:5], float)
    try:
        arm.start(unfold=False); arm.check_heat()
        tell("Hold the arm with both hands, then push it gently sideways"); pan, t0 = raw()[0], time.time()
        while abs(raw()[0] - pan) < NUDGE:                 # nobody there: it would drop on the glass
            if time.time() - t0 > 180:
                raise RuntimeError("nobody pushed the arm for 3 minutes: the motors stay on")
            time.sleep(0.05)
        for k in range(5, 0, -1):
            tell(f"Felt it. Keep holding: the arm goes loose in {k}"); time.sleep(1)
        scr.forget(); arm.bus.disable_torque(FREE, num_retry=3); off = True
        touches = collect(raw, scr, tell)
        np.save(ipad.HERE / "out/byhand.npy", np.array([np.c_[a, b] for a, b in touches], dtype=object), allow_pickle=True)
        v = judge(touches)
        tell("Thank you. Lift the stylus well off the glass and keep holding"); high = 0
        while high < 15:                                   # 1.5 s at 4 cm or more above the glass
            tip = geom.pen_tip(raw(), v[:3])[0][0]; high = high + 1 if tip[2] - v[3] > 4 else 0; time.sleep(0.1)
        arm.goal = {}; arm.start(unfold=False); off = False
        s = setup_from(v, Setup.load()); s.surface, s.tilt, s.soft, s.screen = max(0.2, round(float(v[3]), 2)), ipad.TILT, 0.0, []
        s.forget_paper(); s.pen_measured = time.strftime("%Y-%m-%d %H:%M"); s.save()
        margin, joint, jaws = check(s)
        print(f"Saved. With the iPad there every joint keeps {margin:.0f} deg from its limits ({joint}), the jaws {jaws:.1f} cm from the table."); print("\n".join(ipad.advice(s)))
        tell("The arm holds itself again. Let go slowly"); time.sleep(4)
    finally:
        if off:
            arm.goal = {}; arm.start(unfold=False); print("The motors are on again, where the arm was.", flush=True)
        arm.bus.disconnect(disable_torque=False)
        scr._get("/state", dict(note="", ring=None)); scr.close()


def test():
    """A person who touches near the rings with a trembling hand, an arm with gear play and slightly wrong joint zeros."""
    rng = np.random.default_rng(0)
    for name, zero, slide in (("ordinary", 0.0, 0), ("joint zeros 1 deg wrong", 1.0, 0), ("the iPad slides 2 cm after the fourth touch", 0.0, 2.0)):
        worst, length, refused = [], [], 0
        for _ in range(12):
            true = EXPECT + np.array([rng.uniform(-2, 2), *rng.normal(0, 0.2, 2), rng.uniform(-0.2, 0.3), 0, 0, rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-8, 8)])
            bias = np.r_[rng.normal(0, 1, 4) * zero, 0]; now = dict(t=1e9, q=np.zeros(5), n=0); queue = []

            class Clock:
                time = staticmethod(lambda: now["t"])

                @staticmethod
                def sleep(s):
                    now["t"] += s

            class Scr:
                next = 0

                @staticmethod
                def events(since):
                    return [e for e in queue if e["n"] >= since and e["recv"] <= now["t"] * 1000]

            def tell(note, ring):                         # the person sees a new ring: a touch of 1 s, 1.5 s from now
                k = int(note[0]) - 1; v = true.copy(); v[6] += slide * (k > 3)
                xy = np.array(ring) + rng.normal(0, 0.03, 2); tilt = 62 + rng.normal(0, 4) + {5: 15, 6: -15}.get(k, 0)
                for tilt in np.arange(tilt, 30, -1):       # as upright as the joints let it
                    q, ok = geom.solve(np.r_[setup_from_raw(v, xy[None])[0], v[3]], tilt, v[:3])
                    if ok[0] > 0:
                        break
                now["q"] = q[0] + bias + np.r_[rng.normal(0, 0.4, 4), 0]
                a = now["t"] * 1000 + 1500; n = len(queue)
                queue.extend([dict(n=n, type="down", recv=a + 20), dict(n=n + 1, type="stroke", recv=a + 1020, points=[[*(xy + rng.normal(0, 0.002, 2)), None, 1.2, a - 5e6 + 50 * i] for i in range(21)])])
            touches = collect(lambda: now["q"] + rng.normal(0, 0.05, 5), Scr, tell, Clock)
            try:
                v = judge(touches, say=lambda *_: None)
            except RuntimeError:
                refused += 1; continue
            # what counts: a pen sent to the page's points at 60 deg with the found numbers, where does it really come down?
            g = np.array([(x, y) for x in (.1, .5, .9) for y in (.1, .5, .9)]); q, _ = geom.solve(np.c_[setup_from_raw(v, g), np.full(9, v[3])], 60, v[:3])
            tip = geom.pen_tip(q - bias, true[:3])[0]; worst.append(np.abs(np.c_[tip[:, :2] - setup_from_raw(true, g), tip[:, 2] - true[3]]).max(0) * 10); length.append(abs(v[0] - true[0]))
        w = np.array(worst) if worst else np.full((1, 3), 99.0)
        good = refused == 12 if slide else refused <= 4 * zero and w[:, 2].max() < 5 and w[:, :2].max() < 15
        print(f"  {'pass' if good else 'FAIL'}  {name}: {refused} of 12 refused" + ("" if slide else f"; the pen would come down within {w[:, :2].max():.1f} mm of its place and {w[:, 2].max():.1f} mm of its height (worst); length off by {max(length) * 10:.0f} mm at most"))


if __name__ == "__main__":
    test() if sys.argv[1:] == ["test"] else main()
