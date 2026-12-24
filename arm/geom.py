"""Fast exact arm geometry with a pen in the jaws: pen tip (cm, table frame) <-> joint degrees.

kin.py solves one pose at a time by iteration. This is the same arm in closed form, for thousands of
poses at once, with the pen included. `selftest()` checks it against kin.fk.

Table frame: x cm in front of the axis the arm turns about, y cm to the ARM'S left, z cm above the table.
Tilt: how far the pen points below level (90 = straight down). Pen: (out, side, up) cm of the writing tip
from kin's tip point (between the closed fingertips): along the jaws, to the arm's left, and
perpendicular to both (away from the table when the jaws are level). Roll is held at ROLL throughout.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kin  # noqa: E402

ROLL = 16.0                   # wrist roll where the jaws open sideways and the cables are slack
PEN = (9.0, 0.0, 0.0)         # not measured yet: a marker held along the jaws, tip about 9 cm out
LIM = np.array([kin.limits(j) for j in kin.ARM[:4]])  # deg, pan lift elbow wrist, already 60 raw units inside the stops


def frames(deg5):
    """World transforms (cm) of the five joint frames and the tip frame, for (N,5) degrees."""
    q = np.deg2rad(np.atleast_2d(np.asarray(deg5, float)))
    T = np.broadcast_to(np.eye(4), (len(q), 4, 4))
    out = []
    for i, F in enumerate(kin._CHAIN):
        R = np.zeros((len(q), 4, 4))
        c, s = np.cos(q[:, i]), np.sin(q[:, i])
        R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2], R[:, 3, 3] = c, -s, s, c, 1, 1
        T = T @ F @ R
        out.append(T)
    out.append(T @ kin._TIP)
    out = [o.copy() for o in out]
    for o in out:
        o[:, :3, 3] = o[:, :3, 3] * 100 - [kin.PAN_X, 0, kin.TABLE_Z]
    return out


def axes(deg5):
    """Unit vectors (out, side, up) of the pen's frame, and the tip point."""
    fr = frames(deg5)
    out = fr[5][:, :3, 2]                             # gripper_frame z: the way the fingers point
    pan = -np.deg2rad(np.atleast_2d(deg5)[:, 0])
    side = np.stack([-np.sin(pan), np.cos(pan), 0 * pan], -1)
    return out, side, np.cross(out, side), fr[5][:, :3, 3]


def pen_tip(deg5, pen=PEN):
    """(N,5) degrees -> (N,3) pen tip in the table frame, (N,) tilt in degrees below level."""
    o, s, u, p = axes(deg5)
    return p + pen[0] * o + pen[1] * s + pen[2] * u, np.rad2deg(np.arcsin(np.clip(-o[:, 2], -1, 1)))


def _extract():
    """The arm as a flat three-bar linkage in its own plane (horizontal r, vertical z), from kin's frames."""
    z = np.array([[0, 0, 0, 0, ROLL]], float)
    fr = frames(z)
    P = [fr[i][0, :3, 3] for i in (1, 2, 3)]
    c = [complex(p[0], p[2]) for p in P]
    sgn = []
    for j in (1, 2, 3):                               # which way each joint turns the plane
        d = z.copy(); d[0, j] = 1.0
        a = np.deg2rad(pen_tip(z)[1][0] - pen_tip(d)[1][0])
        sgn.append(np.sign(a))
    o, s, u, p = axes(z)
    return c, np.array(sgn), complex(o[0, 0], o[0, 2]), complex(u[0, 0], u[0, 2]), p[0]


_C, _S, _OUT, _UP, _P0 = _extract()


def solve(xyz, tilt, pen=PEN):
    """Pen tip targets (N,3) cm and tilt (deg, scalar or (N,)) -> (N,5) degrees (roll = ROLL) and (N,)
    margin: degrees to the nearest joint limit (already inside the end stops); negative or nan = not reachable.
    Of the two arm shapes, the one with the upper arm more upright, as in kin.ik."""
    xyz = np.atleast_2d(np.asarray(xyz, float))
    tilt = np.broadcast_to(np.asarray(tilt, float), (len(xyz),))
    lat = _P0[1] + pen[1]                             # pen tip to the left of the arm's own plane (constant)
    rr = np.hypot(xyz[:, 0], xyz[:, 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.sqrt(rr ** 2 - lat ** 2)
        head = np.arctan2(xyz[:, 1], xyz[:, 0]) - np.arcsin(lat / rr)
        a1, a2 = _C[1] - _C[0], _C[2] - _C[1]
        a3 = complex(_P0[0], _P0[2]) + pen[0] * _OUT + pen[2] * _UP - _C[2]
        total = -np.deg2rad(tilt) - np.angle(_OUT)    # sum of the three turns
        w = r + 1j * xyz[:, 2] - a3 * np.exp(1j * total) - _C[0]
        cosb = (np.abs(w) ** 2 - abs(a1) ** 2 - abs(a2) ** 2) / (2 * abs(a1) * abs(a2))
        best = None
        for s in (1, -1):
            b = s * np.arccos(cosb)                   # angle from bar 1 to bar 2
            th2 = b - (np.angle(a2) - np.angle(a1))
            th1 = np.angle(w) - np.angle(a1 + a2 * np.exp(1j * th2))
            th3 = total - th1 - th2
            th = np.stack([th1, th2, th3], -1)
            q = np.rad2deg((th + np.pi) % (2 * np.pi) - np.pi) * _S
            q = np.concatenate([-np.rad2deg(head)[:, None], q, np.full((len(q), 1), ROLL)], 1)
            m = np.minimum(q[:, :4] - LIM[:, 0], LIM[:, 1] - q[:, :4]).min(1)
            if best is None:
                best, bm = q, m
            else:
                both = (m > 0) & (bm > 0)
                take = np.where(both, q[:, 1] < best[:, 1], np.nan_to_num(m, nan=-999) > np.nan_to_num(bm, nan=-999))
                best, bm = np.where(take[:, None], q, best), np.where(take, m, bm)
    return best, bm


def solve_still(xyz, elbow, tilt, pen=PEN):
    """As solve(), but with the elbow at given degrees (scalar or (N,)): shoulder and wrist put the tip in
    place and the pen's angle is whatever comes out, the one nearer `tilt`. For brush strokes: the elbow has
    by far the most play, so it is kept still while the pressure changes."""
    xyz = np.atleast_2d(np.asarray(xyz, float))
    n = len(xyz)
    elbow, tilt = np.broadcast_to(np.asarray(elbow, float), (n,)), np.broadcast_to(np.asarray(tilt, float), (n,))
    lat = _P0[1] + pen[1]
    rr = np.hypot(xyz[:, 0], xyz[:, 1])
    a1, a2 = _C[1] - _C[0], _C[2] - _C[1]
    a3 = complex(_P0[0], _P0[2]) + pen[0] * _OUT + pen[2] * _UP - _C[2]
    wrap = lambda a: np.rad2deg((a + np.pi) % (2 * np.pi) - np.pi)
    best, off = None, None
    with np.errstate(invalid="ignore", divide="ignore"):
        head = np.arctan2(xyz[:, 1], xyz[:, 0]) - np.arcsin(lat / rr)
        w = np.sqrt(rr ** 2 - lat ** 2) + 1j * xyz[:, 2] - _C[0]
        th2 = np.deg2rad(elbow) * _S[1]
        d = a1 + np.exp(1j * th2) * a2               # shoulder to wrist, as one bar
        cosb = (np.abs(w) ** 2 - np.abs(d) ** 2 - abs(a3) ** 2) / (2 * np.abs(d) * abs(a3))
        for s in (1, -1):
            b = s * np.arccos(cosb) - (np.angle(a3) - np.angle(d))
            th1 = np.angle(w) - np.angle(d + a3 * np.exp(1j * b))
            q = np.stack([-np.rad2deg(head), wrap(th1) * _S[0], elbow, wrap(b - th2) * _S[2], np.full(n, ROLL)], 1)
            t = np.abs(wrap(-(th1 + b) - np.angle(_OUT) - np.deg2rad(tilt)))
            if best is None:
                best, off = q, t
            else:
                best, off = np.where((t < off)[:, None], q, best), np.fmin(t, off)
    return best, np.minimum(best[:, :4] - LIM[:, 0], LIM[:, 1] - best[:, :4]).min(1)


def raw(deg5):
    """(N,5) degrees -> (N,5) motor units, rounded and kept inside the stops, as kin.to_raw does."""
    if not np.isfinite(deg5).all():
        raise ValueError("a joint angle that is not a number: the point is out of reach")
    mid = np.array([kin.MID[j] for j in kin.ARM])
    lo = np.array([kin.CALIB[j]["range_min"] + kin.STOP_MARGIN for j in kin.ARM[:4]] + [0])
    hi = np.array([kin.CALIB[j]["range_max"] - kin.STOP_MARGIN for j in kin.ARM[:4]] + [4095])
    return np.clip(np.round(mid + np.asarray(deg5) * kin.K), lo, hi).astype(int)


def unraw(r):
    return (np.asarray(r, float) - np.array([kin.MID[j] for j in kin.ARM])) / kin.K


def lowest(deg5):
    """Lowest of wrist, moving-jaw hinge and tip point, cm above the table (kin.fk's third output)."""
    return kin.fk(np.atleast_2d(deg5))[2] - kin.TABLE_Z


def selftest(n=20000):
    rng = np.random.default_rng(0)
    q = np.concatenate([rng.uniform(LIM[:, 0], LIM[:, 1], (n, 4)), np.full((n, 1), ROLL)], 1)
    _, xyz, _ = kin.fk(q)
    e0 = np.abs(axes(q)[3] - (xyz - [kin.PAN_X, 0, kin.TABLE_Z])).max()
    tip, tilt = pen_tip(q)
    ok = (np.abs(tilt) < 88) & (tip[:, 0] * np.cos(np.deg2rad(q[:, 0])) - tip[:, 1] * np.sin(np.deg2rad(q[:, 0])) > 2)
    f = axes(q)[0]
    ok &= (f[:, 0] * np.cos(np.deg2rad(q[:, 0])) - f[:, 1] * np.sin(np.deg2rad(q[:, 0]))) > 0   # pen not past vertical
    s, m = solve(tip[ok], tilt[ok])
    tip2, tilt2 = pen_tip(s)
    return dict(kin_fk_cm=float(e0), tried=int(ok.sum()), solved=int((m > 0).sum()),
                tip_cm=float(np.abs(tip2 - tip[ok])[m > 0].max()), tilt_deg=float(np.abs(tilt2 - tilt[ok])[m > 0].max()))


if __name__ == "__main__":
    print(selftest())
    print("plane offset of the tip (cm, arm's left):", _P0[1], "limits", LIM.round(1).tolist())
