"""One pen stroke -> a timed joint path for the SO-101, checked before anything could move.

    $PY draw.py preview strokes.npy          # plots only: out/preview.png and the numbers
    $PY draw.py preview circle               # built-in: circle, square, scribbles
    $PY draw.py air strokes.npy   --i-may-move-the-arm   # the same motion 3 cm above the paper
    $PY draw.py paper strokes.npy --i-may-move-the-arm   # on the paper, a photo after each stroke

A stroke is sim.py's: a cubic Bezier, 4 points (x, y) in page fractions, (0, 0) top left. From Python:

    traj = plan(ctrl, setup, mode="paper")   # raises Refused with the reason; never talks to the arm

Every stroke: from the photo pose to 8 mm up-left of the start (page directions), 15 mm above the paper
-> across to the start, always the same way, so the gears' play begins on the known side
-> eased down -> along the curve at DRAW_MM_S, slower in corners -> up -> back to the photo pose.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import geom  # noqa: E402
from page import LEAD, SIZE, Setup  # noqa: E402

HERE = Path(__file__).resolve().parent
RATE = 50               # goals per second
DRAW_MM_S = 12.0        # pen speed on the paper. The servos trail by ~0.1 s, so 12 mm/s is ~1 mm behind
CORNER_MM_S = 2.0       # slowest speed, at a sharp corner
CORNER_ACC = 60.0       # mm/s2 sideways: sets how much corners and tight bends slow down
ALONG_ACC = 60.0        # mm/s2 along the curve
HOVER = 1.5             # cm above the paper between strokes
PRESS = 0.2             # cm below first touch while drawing
FLOOR = 0.6             # cm below first touch: no goal may ever be lower (the 21 Dec rule)
AIR = 3.0               # cm added to every height in air mode
AIR_FLOOR = 2.0         # cm above the paper: no goal lower than this in air mode
T_ACROSS, T_DOWN, T_SETTLE, T_END, T_UP = 0.6, 0.9, 0.16, 0.10, 0.75
DRAW_DEG_S = 25.0       # joint speed limits; the arm has done 25 (arm.py's mean) and 53 (park's peak) before
UPDOWN_DEG_S = 35.0
TRAVEL_DEG_S = 45.0
MARGIN = 3.0            # deg from a joint limit (itself 5 deg inside the stop) that a stroke may come


class Refused(ValueError):
    """This stroke will not be drawn, and why."""


@dataclass
class Traj:
    t: np.ndarray        # s
    deg: np.ndarray      # (N, 5) goals before rounding
    raw: np.ndarray      # (N, 5) goals as motor units
    phase: np.ndarray    # (N,) "in", "across", "down", "draw", "up", "out"
    want: np.ndarray     # (N, 3) page x, y and cm above the paper; nan while travelling
    mode: str
    floor: float         # cm above the paper that no goal may go below
    stats: dict


def bezier(ctrl, n=2000):
    t = np.linspace(0, 1, n)[:, None]
    c = np.asarray(ctrl, float)
    return (1 - t) ** 3 * c[0] + 3 * t * (1 - t) ** 2 * c[1] + 3 * t ** 2 * (1 - t) * c[2] + t ** 3 * c[3]


def check_stroke(ctrl, edge=0.0):
    """The curve, or Refused. Control points may lie off the page; the curve itself may not."""
    c = np.asarray(ctrl, float)
    if c.shape != (4, 2) or not np.isfinite(c).all():
        raise Refused(f"a stroke is 4 points (x, y), got shape {c.shape}" if c.shape != (4, 2) else "the stroke has missing numbers")
    p = bezier(c)
    lo, hi = p.min(0), p.max(0)
    out = max(edge - lo.min(), hi.max() - (1 - edge), 0) * SIZE * 10
    if out > 1e-6:
        raise Refused(f"the curve leaves the page by {out:.1f} mm")
    if np.linalg.norm(np.diff(p, axis=0), axis=1).sum() * SIZE * 10 < 0.5:
        raise Refused("the stroke is shorter than 0.5 mm")
    return p


def timing(p, speed=DRAW_MM_S):
    """Curve points (page fractions) -> page points at RATE, constant speed except for slow corners and ends."""
    mm = p * SIZE * 10
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mm, axis=0), axis=1))]
    n = max(8, int(np.ceil(s[-1] / 0.1)))
    g = np.linspace(0, s[-1], n + 1)
    q = np.stack([np.interp(g, s, mm[:, k]) for k in (0, 1)], 1)
    ds = g[1]
    w = min(4, n // 2)                                # bend measured over about 0.8 mm, so a cusp is a finite bend
    a = np.pad(q, ((w, w), (0, 0)), mode="edge")
    d1, d2 = a[w:-w] - a[:-2 * w], a[2 * w:] - a[w:-w]
    turn = np.abs(np.arctan2(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0], (d1 * d2).sum(1)))
    turn[:1] = turn[-1:] = 0
    v = np.clip(np.sqrt(CORNER_ACC * w * ds / np.maximum(turn, 1e-9)), CORNER_MM_S, speed)
    v[0] = v[-1] = min(1.0, speed)
    v2 = v ** 2
    for i in range(1, n + 1):
        v2[i] = min(v2[i], v2[i - 1] + 2 * ALONG_ACC * ds)
    for i in range(n - 1, -1, -1):
        v2[i] = min(v2[i], v2[i + 1] + 2 * ALONG_ACC * ds)
    v = np.sqrt(v2)
    t = np.r_[0, np.cumsum(ds / (0.5 * (v[1:] + v[:-1])))]
    tt = np.linspace(0, t[-1], max(2, int(np.ceil(t[-1] * RATE)) + 1))
    gg = np.interp(tt, t, g)
    return np.stack([np.interp(gg, g, q[:, k]) for k in (0, 1)], 1) / (SIZE * 10)


def ease(n):
    """n + 1 values from 0 to 1 without a jerk at either end."""
    u = np.arange(n + 1) / n
    return u ** 3 * (10 - 15 * u + 6 * u * u)


def travel(a, b, limit=TRAVEL_DEG_S, min_time=0.5):
    """Eased joint move, no joint faster than `limit`."""
    n = int(np.ceil(max(min_time, 1.875 * np.abs(b - a).max() / limit) * RATE))
    return a + (b - a) * ease(n)[:, None]


# -- where the arm waits while the photo is taken
def _body(deg5, pen):
    """Points on the surface of the moving arm and the pen, cm in the table frame, (N, points, 3)."""
    fr = geom.frames(deg5)
    tip = geom.pen_tip(deg5, pen)[0]
    P = [f[:, :3, 3] for f in fr]
    dirs = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z], float)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    out = []
    for a, b, rad in ((P[1], P[2], 4.5), (P[2], P[3], 4.5), (P[3], P[5], 6.0), (P[5], tip, 1.0)):  # 6 cm: the wrist camera
        for u in np.linspace(0, 1, 6):
            out.append((a + (b - a) * u)[:, None] + rad * dirs)
    return np.concatenate(out, 1)


def hides_sheet(deg5, s: Setup, view, border=1.0):
    """Does any part of the arm stand between the camera and the sheet (tags included)? (N,) bool."""
    C = np.array([s.fwd + view.pos[1] / 10, s.left + view.pos[0] / 10, view.pos[2] / 10])
    p = _body(deg5, s.pen)
    drop = C[2] / np.maximum(C[2] - p[..., 2], 1e-3)
    sh = C[:2] + (p[..., :2] - C[:2]) * drop[..., None]
    from photo import SHEET_MM
    inside = (np.abs(sh[..., 0] - s.fwd) < SHEET_MM[1] / 20 + border) & (np.abs(sh[..., 1] - s.left) < SHEET_MM[0] / 20 + border)
    return (inside & (p[..., 2] < C[2] - 0.5)).any(1)


_POSE = {}


def photo_pose(s: Setup):
    """The quickest pose to reach from the page in which the whole sheet can be seen, also if the camera
    looks down 7 deg more steeply or stands 8 deg to one side of where setup.json says. Facing forward if
    possible: there are boxes on both sides."""
    from photo import View
    key = (s.fwd, s.left, s.tilt, s.lean, *s.pen, *s.camera)
    if key in _POSE:
        return _POSE[key]
    views = [View(min(90, s.camera[0] + d), s.camera[1] * 10, turn=t) for d, t in ((0, 0), (7, 0), (0, 8), (0, -8))]
    ax = [np.arange(lo + 8, hi - 8, 6.0) for lo, hi in geom.LIM[1:]]
    corners = s.joints(np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]], float), HOVER)[0]
    for pans in ((0.0,), (-20.0, 20.0), (-45.0, 45.0), (-70.0, 70.0)):
        g = np.stack(np.meshgrid(np.array(pans), *ax, indexing="ij"), -1).reshape(-1, 4)
        g = np.concatenate([g, np.full((len(g), 1), geom.ROLL)], 1)
        tip, _ = geom.pen_tip(g, s.pen)
        g = g[(tip[:, 2] > 5) & (tip[:, 2] < 40) & (geom.lowest(g) > 5)]
        far = np.abs(g[:, None] - corners[None]).max((1, 2))
        for i in np.argsort(far):
            if far[i] > 100:
                break
            if any(hides_sheet(g[i:i + 1], s, v)[0] for v in views):
                continue
            ways = [travel(g[i], c) for c in corners]
            if min(geom.pen_tip(w, s.pen)[0][:, 2].min() for w in ways) > HOVER - 0.3 and min(geom.lowest(w).min() for w in ways) > 2.5:
                _POSE[key] = g[i]
                return g[i]
    raise Refused("no arm pose leaves the whole sheet visible to a camera there")


# -- the stroke
def plan(ctrl, s: Setup | None = None, mode="paper", start=None, end=None, speed=DRAW_MM_S, press=PRESS):
    """Stroke -> Traj, or Refused. `start`/`end`: joint degrees before and after (default: the photo pose)."""
    s = s or Setup.load()
    if mode not in ("paper", "air"):
        raise ValueError(mode)
    if not 0 <= press <= FLOOR - 0.1:
        raise Refused(f"pressing {press} cm is too near the {FLOOR} cm floor")
    base = AIR if mode == "air" else 0.0
    pts = timing(check_stroke(ctrl), speed)
    home = photo_pose(s) if start is None or end is None else None
    start, end = home if start is None else np.asarray(start, float), home if end is None else np.asarray(end, float)
    up, dn = base + HOVER, base - press
    A = pts[0] - LEAD / SIZE
    rows, names = [], []

    def add(name, xy, h):
        rows.append(np.concatenate([np.broadcast_to(xy, (len(h), 2)), np.asarray(h, float)[:, None]], 1)); names.extend([name] * len(h))

    ends, _ = s.joints(pts[[0, 0, -1, -1]], [up, dn, dn, up])
    slow = lambda a, b, t: int(np.ceil(max(t, 2.1 * np.nanmax(np.r_[0, np.abs(ends[a] - ends[b])]) / UPDOWN_DEG_S) * RATE))
    e = ease(int(T_ACROSS * RATE))[:, None]
    add("across", A + (pts[0] - A) * e, np.full(len(e), up))
    add("down", pts[0], np.r_[up + (dn - up) * ease(slow(0, 1, T_DOWN))[1:], [dn] * int(T_SETTLE * RATE)])
    add("draw", np.concatenate([pts[1:], np.repeat(pts[-1:], int(T_END * RATE), 0)]), np.full(len(pts) - 1 + int(T_END * RATE), dn))
    add("up", pts[-1], dn + (up - dn) * ease(slow(2, 3, T_UP))[1:])
    want = np.concatenate(rows)
    q, m = s.joints(want[:, :2], want[:, 2])
    if not (m > MARGIN).all():
        i = int(np.nanargmin(np.nan_to_num(m, nan=-99)))
        raise Refused(f"out of reach: {'no arm pose' if np.isnan(m[i]) else f'{m[i]:.1f} deg from a joint limit'} at page "
                      f"({want[i, 0]:.2f}, {want[i, 1]:.2f}), {want[i, 2]:.1f} cm up")
    into, out = travel(start, q[0])[:-1], travel(q[-1], end)[1:]
    deg = np.concatenate([into, q, out])
    phase = np.array(["in"] * len(into) + names + ["out"] * len(out))
    want = np.concatenate([np.full((len(into), 3), np.nan), want, np.full((len(out), 3), np.nan)])
    tr = Traj(np.arange(len(deg)) / RATE, deg, geom.raw(deg), phase, want, mode, AIR_FLOOR if mode == "air" else -FLOOR, {})
    inspect(tr, s, m)
    return tr


def inspect(tr: Traj, s: Setup, margin=None):
    """Work out where the rounded motor goals really put the pen; refuse anything over a limit. Fills tr.stats."""
    on = ~np.isnan(tr.want[:, 0])
    back = geom.unraw(tr.raw)
    tip, _ = geom.pen_tip(back, s.pen)
    trim = np.asarray(s.trim)
    w = tr.want[on]
    t = trim[:, 0] + w[:, :1] * trim[:, 1] + w[:, 1:2] * trim[:, 2]
    if s.paper_measured:
        t[:, 2] = 0
    target = np.concatenate([s.to_table(w[:, :2]), (s.plane(w[:, :2]) + w[:, 2])[:, None]], 1) + t
    e = (tip[on] - target) * 10
    h = tip[:, 2] - s.plane(s.to_page(tip[:, :2]))    # height of the goal above the paper, everywhere
    low = float(h.min())
    if low < tr.floor - 1e-9:
        raise Refused(f"a goal {low:.2f} cm from the paper is below the floor ({tr.floor:.1f} cm)")
    trav = ~on
    if (h[trav] < (AIR if tr.mode == "air" else 0) + HOVER - 0.4).any():
        raise Refused(f"the pen would come down to {h[trav].min():.1f} cm above the paper on the way")
    jaws = float(geom.lowest(back).min())
    if jaws < 2.0:
        raise Refused(f"the jaws would come within {jaws:.1f} cm of the table")
    v = np.abs(np.gradient(tr.deg[:, :4], 1 / RATE, axis=0))
    slow = np.isin(tr.phase, ["down", "draw", "up"])
    if v[slow].max() > UPDOWN_DEG_S * 1.1 or v[tr.phase == "draw"].max() > DRAW_DEG_S or v.max() > TRAVEL_DEG_S * 1.05:
        raise Refused(f"too fast: {v[tr.phase == 'draw'].max():.0f} deg/s drawing, {v[slow].max():.0f} going down or up, {v.max():.0f} travelling")
    d = tr.phase[on] == "draw"
    side = np.linalg.norm(e[:, :2], axis=1)
    tr.stats = dict(seconds=float(tr.t[-1]), draw_seconds=float((tr.phase == "draw").sum() / RATE),
                    err_mm=side[d], err_h_mm=np.abs(e[d, 2]), margin=float(np.min(margin)) if margin is not None else None,
                    draw_deg_s=float(v[tr.phase == "draw"].max()), travel_deg_s=float(v.max()), lowest_cm=low, jaws_cm=jaws)
    return tr.stats


# -- shapes for the first test
def circle(c=(0.5, 0.5), r=0.25):
    """Four quarter arcs, clockwise on the page from the left."""
    k, out = 0.5522847498, []
    for a in np.deg2rad([180, 270, 0, 90]):
        p, q = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        out.append(np.array(c) + r * np.array([p, p + k * q, q + k * p, q]))
    return np.array(out)


def line(a, b):
    a, b = np.array(a, float), np.array(b, float)
    return np.array([a, a + (b - a) / 3, a + (b - a) * 2 / 3, b])


def square(lo=0.15, hi=0.85):
    c = [(lo, lo), (hi, lo), (hi, hi), (lo, hi)]
    return np.array([line(c[i], c[(i + 1) % 4]) for i in range(4)])


def scribbles(n=25, seed=0):
    """Half sim.py-like smooth curves, half as sharp as the real sketch strokes; all inside a 6 mm margin."""
    rng, out = np.random.default_rng(seed), []
    while len(out) < n:
        size, bend = np.exp(rng.uniform(np.log(0.07), np.log(0.4))), (1.2, 3.0)[len(out) % 2]
        a = rng.uniform(0, 2 * np.pi) + np.cumsum(np.r_[0, rng.uniform(-bend, bend, 2)])
        c = rng.uniform(0.08, 0.92, 2) + np.r_[np.zeros((1, 2)), np.cumsum(np.stack([np.cos(a), np.sin(a)], 1) * size / 3, 0)]
        p = bezier(c, 200)
        if p.min() > 0.05 and p.max() < 0.95:
            out.append(c)
    return np.array(out)


def load(what):
    built = dict(circle=circle, square=square, scribbles=scribbles)
    c = built[what]() if what in built else np.load(what, allow_pickle=False)
    return c.reshape(-1, 4, 2)


def preview(trajs, ctrls, s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    for c in ctrls:
        p = bezier(c, 200) * SIZE * 10
        ax[0].plot(*p.T, color="0.75", lw=3)
    for tr in trajs:
        xy, _, _ = s.pen_at(geom.unraw(tr.raw))
        for ph, col in (("across", "tab:orange"), ("draw", "tab:blue")):
            ax[0].plot(*(xy[tr.phase == ph] * SIZE * 10).T, color=col, lw=0.8)
    ax[0].set(xlim=(-10, 130), ylim=(130, -10), aspect="equal", title="grey: asked, blue: pen goals, orange: approach (mm)")
    ax[0].plot([0, 120, 120, 0, 0], [0, 0, 120, 120, 0], "k", lw=0.5)
    tr = trajs[0]
    _, h, _ = s.pen_at(geom.unraw(tr.raw))
    ax[1].plot(tr.t, h * 10); ax[1].axhline(tr.floor * 10, color="r", lw=0.8); ax[1].set(title="first stroke: pen goal above the paper (mm), red = floor", xlabel="s", ylim=(-10, 80))
    for k in range(4):
        ax[2].plot(tr.t, tr.deg[:, k], label=geom.kin.ARM[k])
    ax[2].legend(fontsize=8); ax[2].set(title="first stroke: joint goals (deg)", xlabel="s")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["preview", "air", "paper"])
    ap.add_argument("strokes", help=".npy of (N, 4, 2), or circle, square, scribbles")
    ap.add_argument("--first", type=int, help="only the first N strokes")
    ap.add_argument("--speed", type=float, default=DRAW_MM_S, help="mm/s on the paper")
    ap.add_argument("--press", type=float, default=PRESS, help="cm below first touch")
    ap.add_argument("--no-photo", action="store_true")
    ap.add_argument("--bar", type=float, default=100.0, help="measured length of the sheet's 100 mm bar")
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--i-may-move-the-arm", action="store_true", help="only with Felix's go-ahead, somebody at the table")
    a = ap.parse_args()
    s, ctrls = Setup.load(), load(a.strokes)[:a.first]
    if a.mode != "preview" and not a.i_may_move_the_arm:
        sys.exit(f"`{a.mode}` moves the arm. It needs --i-may-move-the-arm, and Felix's go-ahead. Nothing was sent.")
    trajs, kept = [], []
    for i, c in enumerate(ctrls):
        try:
            trajs.append(plan(c, s, "paper" if a.mode == "preview" else a.mode, speed=a.speed, press=a.press)); kept.append(c)
        except Refused as e:
            print(f"stroke {i}: refused, {e}")
    if not trajs:
        sys.exit("Nothing left to draw.")
    st = [t.stats for t in trajs]
    err = np.concatenate([x["err_mm"] for x in st])
    print(f"{len(trajs)} of {len(ctrls)} strokes planned, {sum(x['seconds'] for x in st):.0f} s of motion, {np.median([x['seconds'] for x in st]):.1f} s each.")
    print(f"Pen goals off the wanted line by {np.median(err):.2f} mm (median), {err.max():.2f} mm (worst); joints at least "
          f"{min(x['margin'] for x in st):.1f} deg from a limit; at most {max(x['draw_deg_s'] for x in st):.0f} deg/s drawing, "
          f"{max(x['travel_deg_s'] for x in st):.0f} travelling.")
    if a.mode == "preview":
        Path(a.out).mkdir(exist_ok=True)
        preview(trajs, kept, s, Path(a.out) / "preview.png"); print(f"Picture: {a.out}/preview.png")
        return
    import rig
    rig.run(trajs, s, a)


if __name__ == "__main__":
    main()
