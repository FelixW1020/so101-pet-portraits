"""Sets how stiffly the base, shoulder, elbow and wrist hold (the motors' P gain). LeRobot sets 16 to avoid shaking; the factory value is 32.

    $PY stiff.py 32 --i-may-move-the-arm      # before `rig.py touch`: the arm rises about 1 to 3 cm, because it hangs less
    $PY stiff.py 16 --i-may-move-the-arm      # back, at the end of the session

At 16 the pen hung 11 to 30 mm below its goal, depending on how it got there; at 32 it hung 14 to 16 mm (24 Dec, tilt 50, page 29 cm out).
Touch again after changing it: the calibration holds for one stiffness only."""
import sys
import time
import numpy as np, geom, rig
from page import Setup
if sys.argv[2:] != ["--i-may-move-the-arm"] or sys.argv[1] not in ("16", "20", "24", "28", "32"):
    sys.exit(__doc__)
want = int(sys.argv[1]); s = Setup.load(); a = rig.gd_arm().Arm(); J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]; P = lambda: {j: int(v) for j, v in a.bus.sync_read("P_Coefficient", normalize=False, num_retry=3).items()}
tip = lambda: geom.pen_tip(np.array([geom.kin.to_deg(a.raw())[:5]], float), s.pen)[0][0].round(2).tolist()
print("before", P(), "tip", tip()); was = P()
if tip()[2] < 6 and set(was.values()) != {want}: sys.exit("the tip is too low to change the stiffness here: photo-pose first")
while was != {j: want for j in was}:                  # each motor from its own value, 2 at a time
    was = {j: v + max(-2, min(2, want - v)) for j, v in was.items()}
    for j in J: a.bus.write("P_Coefficient", j, was[j], normalize=False, num_retry=3)
    time.sleep(0.15)
z = []
for _ in range(20): z.append(tip()[2]); time.sleep(0.05)
print("after ", P(), "tip", tip(), f"shaking {10 * (max(z) - min(z)):.1f} mm in 1 s", "temps", a.temps()); a.bus.disconnect(disable_torque=False)
