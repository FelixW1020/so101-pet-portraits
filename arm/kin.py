"""SO-101 follower kinematics: joint degrees <-> gripper tip position.

Copied unchanged from ../../geometry_dash/kin.py on 23 Dec 2026 (that repository is public and is not
edited from here).

Copied from the hand-video project's point.py (tested on this arm on 2026-12-20: all 12 mat
positions within 3 mm), so this project does not depend on that repository.

Units: centimetres and LeRobot degrees (raw motor units centred on the middle of each joint's
calibrated range, 4095/360 raw units per degree). "Tip" is the point between the closed
fingertips (the URDF's gripper_frame). Pitch is how far the fingers point below level.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ARM = JOINTS[:5]
CALIBRATION = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower" / (
    os.environ.get("FOLLOWER_ID", "my_follower") + ".json")
CALIB = json.loads(CALIBRATION.read_text())
MID = {j: (CALIB[j]["range_min"] + CALIB[j]["range_max"]) / 2 for j in JOINTS}  # LeRobot's zero degrees
K = 4095 / 360.0  # raw units per degree
STOP_MARGIN = 60  # raw units kept clear of each end stop
TABLE_Z = -0.5    # cm: model height of the tip point when the closed fingertips touch the table

# Joint frames from the URDF (TheRobotStudio/SO-ARM100, so101_new_calib.urdf): (xyz m, rpy rad).
CHAIN = [((0.0388353, 0.0, 0.0624), (3.14159, 0.0, -3.14159)),          # shoulder_pan
         ((-0.0303992, -0.0182778, -0.0542), (-1.5708, -1.5708, 0.0)),   # shoulder_lift
         ((-0.11257, -0.028, 0.0), (0.0, 0.0, 1.5708)),                  # elbow_flex
         ((-0.1349, 0.0052, 0.0), (0.0, 0.0, -1.5708)),                  # wrist_flex
         ((0.0, -0.0611, 0.0181), (1.5708, 0.0486795, 3.14159))]         # wrist_roll
TIP = ((-0.0079, -0.000218121, -0.0981274), (0.0, 3.14159, 0.0))         # gripper_frame
JAW = ((0.0202, 0.0188, -0.0234), (1.5708, 0.0, 0.0))                    # moving-jaw hinge
PAN_X = CHAIN[0][0][0] * 100


def _frame(xyz, rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    T = np.eye(4)
    T[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    T[:3, 3] = xyz
    return T


_CHAIN = [_frame(*c) for c in CHAIN]
_TIP, _JAW = _frame(*TIP), _frame(*JAW)


def tip_transform(deg):
    """4x4 pose of the tip frame (metres) for joint degrees (..., 5)."""
    q = np.deg2rad(np.asarray(deg, float))
    T = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4))
    for i, F in enumerate(_CHAIN):
        c, s = np.cos(q[..., i]), np.sin(q[..., i])
        Rz = np.zeros(q.shape[:-1] + (4, 4))
        Rz[..., 0, 0], Rz[..., 0, 1], Rz[..., 1, 0], Rz[..., 1, 1], Rz[..., 2, 2], Rz[..., 3, 3] = c, -s, s, c, 1, 1
        T = T @ F @ Rz
    return T @ _TIP


def fk(deg):
    """deg (..., 5) -> (r cm from the pan axis, z cm, pitch deg below level), tip xyz cm,
    and the lowest of wrist / jaw hinge / tip in cm."""
    q = np.deg2rad(np.asarray(deg, float))
    T = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4))
    low = np.full(q.shape[:-1], np.inf)
    wrist_roll = None
    for i, F in enumerate(_CHAIN):
        c, s = np.cos(q[..., i]), np.sin(q[..., i])
        Rz = np.zeros(q.shape[:-1] + (4, 4))
        Rz[..., 0, 0], Rz[..., 0, 1], Rz[..., 1, 0], Rz[..., 1, 1], Rz[..., 2, 2], Rz[..., 3, 3] = c, -s, s, c, 1, 1
        T = T @ F @ Rz
        if i >= 3:
            low = np.minimum(low, T[..., 2, 3])
        if i == 4:
            wrist_roll = T[..., :3, 3]
    tip = (T @ _TIP)[..., :3, 3]
    low = np.minimum(low, np.minimum(tip[..., 2], (T @ _JAW)[..., 2, 3])) * 100
    v = tip - wrist_roll
    pitch = np.rad2deg(np.arcsin(-v[..., 2] / np.linalg.norm(v, axis=-1)))
    r = np.hypot(tip[..., 0] * 100 - PAN_X, tip[..., 1] * 100)
    return np.stack([r, tip[..., 2] * 100, pitch], -1), tip * 100, low


def table_xy(tip_xyz):
    """Model tip xyz (cm) -> (cm in front of the pan axis, cm to the arm's left)."""
    return np.array([tip_xyz[..., 0] - PAN_X, tip_xyz[..., 1]]).T


def limits(j):
    lo, hi = CALIB[j]["range_min"], CALIB[j]["range_max"]
    return (lo + STOP_MARGIN - MID[j]) / K, (hi - STOP_MARGIN - MID[j]) / K


def to_deg(raw: dict) -> np.ndarray:
    return np.array([(raw[j] - MID[j]) / K for j in JOINTS])


def to_raw(deg, joints=JOINTS) -> dict:
    out = {}
    for j, d in zip(joints, deg):
        lo, hi = CALIB[j]["range_min"], CALIB[j]["range_max"]
        v = round(MID[j] + d * K)
        if hi - lo < 3900:  # joints with end stops (wrist_roll turns fully)
            v = min(hi - STOP_MARGIN, max(lo + STOP_MARGIN, v))
        out[j] = int(min(4095, max(0, v)))
    return out


_GRID = None


def _newton(tgt, seed):
    q = np.array(seed, float)
    for _ in range(50):
        full = np.array([0, *q, 0.0])
        e = tgt - fk(full)[0]
        if np.abs(e).max() < 0.02:
            ok = all(lo <= v <= hi for v, (lo, hi) in zip(q, (limits(j) for j in ARM[1:4])))
            return q if ok else None
        J = np.zeros((3, 3))
        for i in range(3):
            d = full.copy()
            d[1 + i] += 0.2
            J[:, i] = (fk(d)[0] - fk(full)[0]) / 0.2
        q = q + np.clip(np.linalg.lstsq(J, e, rcond=None)[0], -8, 8)
    return None


def ik(r, z, pitch, seed=None):
    """shoulder_lift, elbow_flex, wrist_flex (deg) putting the tip at r, z (model cm) with this pitch.
    With a seed, stay on the seed's arm shape; without one, take the more upright upper arm.
    None when no solution lies inside the joint limits."""
    global _GRID
    tgt = np.array([r, z, pitch], float)
    if seed is not None:
        q = _newton(tgt, seed)
        if q is not None and np.abs(q - seed).max() < 25:
            return q
    if _GRID is None:
        axes = [np.arange(*limits(j), 8.0) for j in ARM[1:4]]
        g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        full = np.concatenate([np.zeros((len(g), 1)), g, np.zeros((len(g), 1))], 1)
        _GRID = (g, fk(full)[0])
    g, got = _GRID
    cost = (got[:, 0] - r) ** 2 + (got[:, 1] - z) ** 2 + ((got[:, 2] - pitch) / 4) ** 2
    found = [q for q in (_newton(tgt, s) for s in g[np.argsort(cost)[:8]]) if q is not None]
    return min(found, key=lambda q: q[0]) if found else None


def solve(fwd, left, height, pitch, seed=None):
    """Table-frame tip target (cm forward of the pan axis, cm to the arm's left, cm above the table)
    -> (pan, lift, elbow, wrist) degrees, or None."""
    r = float(np.hypot(fwd, left))
    pan = -np.rad2deg(np.arctan2(left, fwd))
    q = ik(r, height + TABLE_Z, pitch, seed=seed)
    return None if q is None else np.array([pan, *q])
