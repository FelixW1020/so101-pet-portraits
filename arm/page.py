"""Where the 120 mm page lies in front of the arm, and which placement and pen angle suit the arm best.

    $PY page.py                     # the placement in use, with its margins
    $PY page.py --search            # compare placements and pen angles for the pen in setup.json
    $PY page.py --search --out 6    # the same for a marker that sticks out 6 cm
    $PY page.py --search --pen 8.7 --save   # the marker as measured: use the best placement for it from now on
    $PY page.py --ipad --pen 9 --save       # the iPad instead of paper, with a stylus that sticks out 9 cm (measured)

Page coordinates are sim.py's: (x, y) from 0 to 1, x right and y down in the flattened page photo.
The page's TOP edge is the one nearest the arm, so the drawing is the right way up for someone facing
the arm and in the scene camera's own picture. That makes page x run towards the ARM'S left (the
camera's right) and page y run away from the arm.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geom  # noqa: E402

HERE = Path(__file__).resolve().parent
SETUP = HERE / "setup.json"
SIZE = 12.0            # cm, the drawing area
SHEET = (27.94, 21.59) # cm, Letter: across the arm's front, and away from the arm
LEAD = 0.8             # cm, how far to the page's top left of a stroke the pen starts its approach
SAG = 2.0              # cm: the arm hangs 1-2 cm below its goal, so goals must be able to go this much higher
MIN_MARGIN = 10.0      # deg to the nearest joint limit that the search asks for (limits are 5 deg inside the stops)
MIN_JAWS = 2.0         # cm between the table and the wrist, jaw hinge and fingertips


@dataclass
class Setup:
    """All lengths cm, angles deg. `pen` = geom.PEN: tip past the fingertips, to the arm's left, up."""
    fwd: float = 24.0            # page centre in front of the arm's turning axis
    left: float = 0.0            # page centre to the arm's left
    turn: float = 0.0            # deg the page is turned, seen from above, anticlockwise (paper: 0, it is laid straight; iPad: measured)
    surface: float = 0.0         # cm the drawing surface lies above the table (paper 0, iPad 0.7)
    tilt: float = 70.0           # pen angle below level while drawing (90 = straight down)
    lean: float = 3.0            # deg the pen leans back per cm of lift above the paper: gives the wrist room
    pen: list = field(default_factory=lambda: list(geom.PEN))
    soft: float = 0.0            # brush: length of the soft tip past the hard part that holds it (0 = not measured)
    deep: float = 0.3            # brush: cm of press below first touch at pressure 1
    camera: list = field(default_factory=lambda: [38.0, 78.0])   # deg it looks down, cm from the page's middle
    pen_measured: str = ""       # when the pen was measured ("" = never)
    paper_z: list = field(default_factory=lambda: [0.0, 0.0, 0.0])   # goal height of the tip at first touch:
    paper_m: list = field(default_factory=lambda: [0.0, 0.0, 0.0])   # the same plane as the encoders saw it
    screen: list = field(default_factory=list)     # iPad: size of its page in points when it was touched. Another size = the page moved
    paper_measured: str = ""     #   z = a + b*x + c*y over the page (from rig.py touch); "" = never measured
    eye: list = field(default_factory=lambda: [[0.0] * 3 for _ in range(2)])   # cm the encoders see the tip beside its real place (fwd, left), over the page
    trim: list = field(default_factory=lambda: [[0.0] * 3 for _ in range(3)])  # cm to add to goals (fwd, left, up),
    #                                each a + b*x + c*y over the page: cancels the sag the encoders showed

    @classmethod
    def load(cls):
        return cls(**json.loads(SETUP.read_text())) if SETUP.exists() else cls()

    def save(self):
        SETUP.write_text(json.dumps(asdict(self), indent=1) + "\n")

    def forget_paper(self):
        """The measured paper heights hold for one pen in one grip."""
        self.paper_z, self.paper_m, self.paper_measured, self.trim = [self.surface, 0.0, 0.0], [self.surface, 0.0, 0.0], "", Setup().trim
        self.eye = Setup().eye

    # -- page <-> table
    def to_table(self, xy):
        """(..., 2) page fractions -> (..., 2) cm (in front of the axis, to the arm's left)."""
        xy = np.asarray(xy, float)
        c, s = np.cos(np.deg2rad(self.turn)), np.sin(np.deg2rad(self.turn))
        a, b = xy[..., 1] - 0.5, xy[..., 0] - 0.5
        return np.stack([self.fwd + SIZE * (c * a - s * b), self.left + SIZE * (s * a + c * b)], -1)

    def to_page(self, fl):
        fl = np.asarray(fl, float)
        c, s = np.cos(np.deg2rad(self.turn)), np.sin(np.deg2rad(self.turn))
        a, b = fl[..., 0] - self.fwd, fl[..., 1] - self.left
        return np.stack([(c * b - s * a) / SIZE + 0.5, (c * a + s * b) / SIZE + 0.5], -1)

    def found_at(self, xy, table):
        """The page points `xy` turned out to lie at `table` (cm forward, left): move and turn the page to fit.
        -> mm each point is still off."""
        p, q = (np.asarray(xy, float)[:, ::-1] - 0.5) * SIZE, np.asarray(table, float)
        u, _, vt = np.linalg.svd((p - p.mean(0)).T @ (q - q.mean(0)))
        R = vt.T @ np.diag([1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
        self.turn = round(float(np.rad2deg(np.arctan2(R[1, 0], R[0, 0]))), 3)
        self.fwd, self.left = (round(float(v), 3) for v in q.mean(0) - R @ p.mean(0))
        return np.linalg.norm(self.to_table(xy) - q, axis=1) * 10

    def plane(self, xy):
        """Goal height of the pen tip at which it first touches the paper (0 until measured)."""
        a, b, c = self.paper_z
        return a + b * np.asarray(xy)[..., 0] + c * np.asarray(xy)[..., 1]

    def tilt_at(self, h):
        """Pen angle at h cm above the paper. It keeps leaning the same way through the touch, so no joint turns
        back at that moment (with the lean stopping at the paper, the elbow did: 1 deg, its gear play)."""
        return self.tilt - self.lean * np.asarray(h, float)

    def aim(self, xy, h):
        """Where the encoders should see the tip when it is at `xy`, h cm above the paper: (N, 4) cm forward, left,
        up, and the pen's angle. rig.py steers brush strokes by it."""
        xy = np.atleast_2d(np.asarray(xy, float))
        m, e = np.asarray(self.paper_m), np.asarray(self.eye)
        return np.concatenate([self.to_table(xy) + e[:, 0] + xy @ e[:, 1:].T, (m[0] + xy @ m[1:] + h)[:, None], self.tilt_at(h)[:, None]], 1)

    def joints(self, xy, h, trim=True, elbow=None):
        """Page points (N,2) and heights above the paper (cm; negative = pressing) -> joint degrees (N,5), margin (N,).
        elbow: keep it at these degrees instead of keeping the pen's angle."""
        xy = np.atleast_2d(np.asarray(xy, float))
        h = np.broadcast_to(np.asarray(h, float), (len(xy),))
        p = np.concatenate([self.to_table(xy), (self.plane(xy) + h)[:, None]], 1)
        if trim:
            t = np.asarray(self.trim)
            off = t[:, 0] + xy[:, :1] * t[:, 1] + xy[:, 1:] * t[:, 2]
            if self.paper_measured:       # the touch heights were measured with the sag in them already
                off[:, 2] = 0
            p = p + off
        return geom.solve(p, self.tilt_at(h), self.pen) if elbow is None else geom.solve_still(p, elbow, self.tilt_at(h), self.pen)

    def pen_at(self, deg5):
        """Joint degrees -> (page xy, height above the paper cm, tilt deg), without sag or trim."""
        tip, tilt = geom.pen_tip(deg5, self.pen)
        xy = self.to_page(tip[:, :2])
        return xy, tip[:, 2] - self.plane(xy), tilt


def volume(n=9, hmax=1.5, sag=SAG):
    """Page points and heights that must be reachable: the page, the approach from its top left, pressing
    3 mm into the paper, up to hmax above it, and `sag` more for goals above the wanted height."""
    u = np.unique(np.r_[-LEAD / SIZE, np.linspace(0, 1, n)])
    X, Y, H = np.meshgrid(u, u, np.linspace(-0.3, hmax + sag, 6), indexing="ij")
    return np.stack([X, Y], -1).reshape(-1, 2), H.ravel()


def check(s: Setup, hmax=1.5, sag=SAG):
    """Worst margin (deg) over the volume and which joint sets it, and the lowest jaw or wrist height (cm)."""
    xy, h = volume(hmax=hmax, sag=sag)
    q, m = s.joints(xy, h, trim=False)
    if np.isnan(m).any():
        return -99.0, "out of reach", np.nan
    i = int(np.argmin(m))
    side = np.minimum(q[i, :4] - geom.LIM[:, 0], geom.LIM[:, 1] - q[i, :4])
    return float(m[i]), geom.kin.ARM[int(np.argmin(side))], float(geom.lowest(q).min())


def step_size(s: Setup):
    """mm the pen moves on the paper for one motor unit (0.088 deg) of each joint, worst over the page."""
    xy, _ = volume(5)
    q, _ = s.joints(np.clip(xy, 0, 1), 0.0, trim=False)
    base = geom.pen_tip(q, s.pen)[0]
    out = []
    for j in range(4):
        d = q.copy(); d[:, j] += 1 / geom.kin.K
        out.append(np.linalg.norm((geom.pen_tip(d, s.pen)[0] - base), axis=1).max() * 10)
    return np.array(out)


def off_by_1cm(s: Setup, hmax=1.5):
    """Worst margin if the sheet lies 1 cm off or the pen sticks out 1 cm more or less than believed."""
    p = s.pen
    return min(check(Setup(fwd=s.fwd + a, left=s.left + b, tilt=s.tilt, lean=s.lean, pen=[p[0] + c, *p[1:]], surface=s.surface, paper_z=[s.surface, 0.0, 0.0]), hmax)[0]
               for a, b, c in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (1, 1, 1), (-1, 1, 1)))


def search(pen, verbose=True, surface=0.0):
    """The steepest pen angle that keeps MIN_MARGIN over the page and 5 deg with everything 1 cm off
    (drawing) and as placed (air mode). Each angle gets the distance that is safest when 1 cm off."""
    rows = []
    for tilt in np.arange(85, 54, -2.5):
        best = None
        for lean in (0.0, 3.0, 5.0):
            for fwd in np.arange(15, 31, 0.5):
                s = Setup(fwd=float(fwd), tilt=float(tilt), lean=lean, pen=list(pen), surface=surface, paper_z=[surface, 0.0, 0.0])
                m, joint, jaws = check(s)
                if m < -20 or jaws < MIN_JAWS or (best and m < best[4]):   # cannot beat the best: skip the slow part
                    continue
                r = off_by_1cm(s)
                if best is None or r > best[4] + 0.3:
                    best = (s, m, joint, jaws, r)
        if best is None:
            continue
        s, m, joint, jaws, r = best
        air = check(s, hmax=4.5)[0]
        rows.append((s, m, r, air))
        if verbose:
            show = lambda v: "no reach" if v < -90 else f"{v:8.1f}"
            print(f"tilt {tilt:4.1f}  page centre {s.fwd:4.1f} cm out  lean {s.lean:.0f}/cm  margin {show(m)} ({joint:13s})  "
                  f"1 cm off {show(r)}  air mode {show(air)}  jaws {jaws:.1f} cm up")
    off = 15 if surface else 5                  # paper is laid under the pen; the iPad may lie 1 cm off and stay there
    good = [r for r in rows if r[1] >= MIN_MARGIN and r[2] >= off and r[3] >= 5]
    return (good or [max(rows, key=lambda r: min(r[1:]))])[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--out", type=float, help="cm the writing tip sticks out past the closed fingertips")
    ap.add_argument("--pen", type=float, help="the same, MEASURED with a ruler on the marker as it sits in the jaws")
    ap.add_argument("--soft", type=float, help="brush: cm of soft tip past its hard holder, MEASURED (0 = a marker is in the jaws)")
    ap.add_argument("--deep", type=float, help="brush: cm of press at pressure 1")
    ap.add_argument("--camera", type=float, nargs=2, metavar=("DEG", "CM"), help="how steeply the camera looks down and how far it is "
                    "(photo.py prints both): the arm's photo pose depends on it")
    ap.add_argument("--ipad", action="store_true", help="draw on the iPad: sets --surface and the placement for it (ipad.py)")
    ap.add_argument("--surface", type=float, help="cm the drawing surface lies above the table: 0.7 for the iPad, 0 for paper")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    s = Setup.load()
    if a.pen or a.out:
        s.pen, s.pen_measured = [a.pen or a.out, *s.pen[1:]], time.strftime("%Y-%m-%d %H:%M") if a.pen else ""
    new_tip = a.soft is not None and a.soft != s.soft
    s.soft, s.deep = (s.soft if a.soft is None else a.soft), (s.deep if a.deep is None else a.deep)
    if a.camera:
        s.camera = list(a.camera)
    if a.ipad:
        import ipad
        if a.search or a.soft:
            sys.exit("--ipad has its own placement and takes no brush: leave --search and --soft away.")
        a.surface, a.soft = ipad.SURFACE, 0.0
        s.fwd, s.left, s.turn, s.tilt, s.lean = ipad.FWD, 0.0, 0.0, ipad.TILT, 3.0
    new_top = a.surface is not None and a.surface != s.surface
    if new_top:
        s.surface, s.turn = a.surface, 0.0
    if a.search:
        best = search(s.pen, surface=s.surface)[0]
        s.fwd, s.left, s.tilt, s.lean = best.fwd, best.left, best.tilt, best.lean
    m, joint, jaws = check(s)
    deep = 15.78 if s.surface else SHEET[1]                                     # the iPad's screen, or the sheet
    d1, d2 = s.fwd - deep / 2, s.fwd + deep / 2
    print(f"\nPen {s.pen[0]:.1f} cm out{'' if s.pen_measured else ' (NOT measured)'}: page centre {s.fwd:.1f} cm in front of the "
          f"turning axis, pen {s.tilt:.1f} deg below level, leaning back {s.lean:.0f} deg per cm of lift.")
    print(f"Worst joint margin {m:.1f} deg ({joint}) drawing, {check(s, hmax=4.5)[0]:.1f} deg in air mode; jaws at least {jaws:.1f} cm up.")
    print(f"The {'screen' if s.surface else 'sheet'}'s near edge is {d1:.1f} cm and its far edge {d2:.1f} cm from the axis.")
    print("One motor unit moves the pen by up to " + ", ".join(f"{v:.2f} mm ({j})" for j, v in zip(geom.kin.ARM, step_size(s))))
    if s.soft:
        import draw
        try:
            print(f"Brush: soft tip {s.soft * 10:.0f} mm, deepest press {s.deep * 10:.1f} mm, no goal lower than {draw.brush_floor(s, s.deep) * 10:.1f} mm under first touch.")
        except draw.Refused as e:
            sys.exit(f"Not saved: {e}")
    if a.save:
        if a.search or a.pen or a.out or a.ipad or new_tip or new_top:                     # a new pen or placement voids the measured heights
            s.forget_paper()
        s.save()
        print(f"Saved {SETUP}")


if __name__ == "__main__":
    main()
