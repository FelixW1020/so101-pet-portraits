"""Which settings give the least bumpy lines that the iPad still feels? Draws the same six lines with each setting and measures the raw ink (bumps.py).

    $PY trial.py --i-may-move-the-arm                 # about 4 minutes; Ctrl+C lifts the pencil and holds
    $PY trial.py --only new light --i-may-move-the-arm
    $PY trial.py test                                 # on a pretend arm

It only reports. The numbers used for drawing stay in steady.json until somebody changes them."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
import bumps  # noqa: E402
import draw  # noqa: E402
import steady  # noqa: E402

HERE = Path(__file__).resolve().parent
LINES = HERE.parent / "runs/speech/said/1226_122123/strokes.npy"      # the dog of 26 Dec
PICK = [0, 2, 9, 12, 15, 16]                                          # side, ear, half an eye, chin, forehead, inside of an ear
#            press cm, mm/s, mm/s2 in curves, how much of an error is corrected at once
SETTINGS = {"new": (.65, 36, 60, .6), "gentle": (.65, 36, 60, .2), "slow": (.65, 18, 60, .6), "fast": (.65, 36, 150, .6), "light": (.55, 36, 60, .6), "again": (.65, 36, 60, .6)}
LANDINGS = {"moving": (0.45, 0.0), "short": (0.0, 0.0), "half": (0.2, 0.1)}      # T_IN, T_STAND (s): how much is pressed before the line starts. `moving` begins at 2.9 mm and lost lines
SETTINGS |= {k: SETTINGS["new"] for k in LANDINGS}; FIRST = list(SETTINGS)[:6]


OLD = draw.T_IN, draw.T_STAND


def lines(s, press, speed, acc):
    draw.CORNER_ACC = draw.ALONG_ACC = float(acc); out = []
    for c in np.load(LINES).astype(float)[PICK][:, :, :2]:
        v = speed
        while True:
            try:
                out.append((c, draw.plan(c, s, "paper", speed=v, press=press))); break
            except draw.Refused as e:
                if "too fast" not in str(e) or v < 12:
                    raise
                v *= .85
    return out


def go(rig, cam, R, names, out, say=print):
    rows = {}
    for name in names:
        press, speed, acc, part = SETTINGS[name]; n = steady.numbers(); n[0], n[2], n[11] = part, part / 2, press; draw.T_IN, draw.T_STAND = LANDINGS.get(name, OLD); rig.steady = n; k = lines(rig.s, press, speed, acc); again = []
        o = out / name; o.mkdir(parents=True); book = R.Book(o, rig.s, dict(name=f"trial {name}", steady=n.tolist(), speed=speed, acc=acc)); rig.lifted = None
        R.session(rig, [t for _, t in k], [c for c, _ in k], [{}] * len(k), dict(name=f"trial {name}"), book, cam, say=lambda *t: again.append(t) if "once more" in str(t[0]) else None); book.save()
        rows[name] = bumps.table(o); say(bumps.say(name, rows[name]) + f" | drawn again {len(again)}")
    return rows


def test():
    import tempfile
    import check
    R, real, fresh, _ = check.pretend(); r, bus = fresh(); good = True
    for k in "fwd left turn surface tilt lean pen paper_z paper_m eye trim pen_measured paper_measured screen".split():
        setattr(r.s, k, getattr(real, k))
    r.s.pen_measured, r.s.paper_measured = "2026-01-01 00:00", "2026-01-01 00:01"; draw.FLOOR = draw.FLOOR_IPAD; all_ = []

    class Pad:                                                       # draws what was asked for, with stairs
        n, ink = 0, []
        clear = classmethod(lambda c, name="": c.ink.clear())
        strokes = classmethod(lambda c: list(c.ink))

        @classmethod
        def page(c, path=None):
            if path and "blank" not in str(path):
                Path(path).with_suffix(".strokes.json").write_text(json.dumps([k.tolist() for k in c.ink]))
            return None, ""
    deep = []

    def stroke(tr, shot=None, gap=None):
        deep.append(-min(r.height(q) for q in tr.raw)); d = tr.phase == "draw"; Pad.ink.append(np.round(tr.want[d][:, :2] * 80) / 80); r.rows = [(0.0, "draw", tr.deg[0].tolist(), tr.deg[0].tolist(), tr.deg[0].tolist(), None)] * 3; return shot(), None
    r.stroke, r.goto = stroke, lambda *a, **k: None; said = []
    rows = go(r, Pad, R, list(SETTINGS), Path(tempfile.mkdtemp()), say=lambda t: (said.append(t), print("  ", t)))
    for name, yes, more in (("every setting draws six lines", [len(v) for v in rows.values()] == [6] * len(SETTINGS), ""), ("no goal deeper than allowed", max(deep) < steady.DEEPEST + .04, f"{max(deep) * 10:.1f} mm"), ("stairs are measured", all(.2 < np.nanmean([x['bumps'] for x in v]) < .8 for v in rows.values()), "")):
        good &= yes; print(f"  {'pass' if yes else 'FAIL'}  {name}  {more}")
    sys.exit(not good)


def main():
    if sys.argv[1:] == ["test"]:
        return test()
    if "--i-may-move-the-arm" not in sys.argv:
        sys.exit("This moves the arm. It needs --i-may-move-the-arm, and Felix's go-ahead. Nothing was sent.\n\n" + __doc__)
    import rig as R
    from ipad import Screen
    names = [a for a in sys.argv[1:] if a in SETTINGS] or FIRST; s = steady.setup()
    if not (s.pen_measured and s.paper_measured and s.paper_measured[:16] >= s.pen_measured):
        sys.exit("`rig.py touch --ipad` first.")
    cam = Screen(); cam.clear("trial")
    if cam.shape != s.screen:
        sys.exit("The iPad's page has another size than when it was touched: `rig.py touch --ipad` again.")
    _, rig = R.connect(s); rig.hold = False; out = HERE / "out" / time.strftime("trial_%m%d_%H%M%S")
    try:
        R.guarded(rig, lambda: go(rig, cam, R, names, out))
    finally:
        rig.arm.bus.disconnect(disable_torque=False); cam.close()
    print("Recorded in", out)


if __name__ == "__main__":
    main()
