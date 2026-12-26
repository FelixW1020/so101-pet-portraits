"""Camera picture of the sheet -> the 120 mm page, square, the right way up, evenly lit.

    $PY photo.py pdf                          # sheet.pdf (Letter, landscape) to print at 100 %
    $PY photo.py flatten in.jpg out.png       # flatten a saved picture
    $PY photo.py test                         # synthetic camera pictures: flattening error and line quality
    $PY photo.py take out.png --i-may-use-the-camera

The sheet carries ten ArUco tags (30 mm, 4x4, ids 0-9) around the drawing area, none inside it. Tags
rather than the paper's corners: each tag gives four points and says which it is, so the page is always
turned the right way, the arm or a hand may hide several, and nothing depends on the table's colour.
Page coordinates are sim.py's: x right, y down, 0-1 over 120 mm. The top of the page is the arm's side.

The result is greyscale 0-1 like sim.photo: bare paper is 0.9, ink is darker.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PAGE_MM = 120.0
SHEET_MM = (279.4, 215.9)      # Letter, landscape
TAG_MM = 30.0
# tag id -> centre, mm from the middle of the sheet, x right, y down
TAGS = {i: c for i, c in enumerate([(-110, -81), (-37, -81), (37, -81), (110, -81), (110, 0),
                                    (110, 81), (37, 81), (-37, 81), (-110, 81), (-110, 0)])}
CROSSES = {"P1": (-72.0, 0.0), "P2": (72.0, 0.0)}   # the pen points at these to place the sheet
BAR_X = 86.0                   # the 100 mm bar for checking the printer's scale
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
FOCAL = 1065.0                 # px at 1280 x 720, assumed (hand_video assumes 640 px at 640 x 480: the same lens)
PAPER = 0.9                    # brightness given to bare paper


def tag_bits(i):
    """6 x 6 cells, 1 = black."""
    return (cv2.aruco.generateImageMarker(DICT, i, 6, borderBits=1) < 128).astype(int)


def tag_corners(i, tags=None, size=None):
    c, h = np.array((tags or TAGS)[i], float), (size or TAG_MM) / 2
    return c + np.array([[-h, -h], [h, -h], [h, h], [-h, h]])


# -- the printed sheet
def write_pdf(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    W, H = SHEET_MM
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-W / 2, W / 2); ax.set_ylim(H / 2, -H / 2); ax.axis("off")
    cell = TAG_MM / 6
    for i in TAGS:
        x0, y0 = tag_corners(i)[0]
        ax.add_patch(Rectangle((x0, y0), TAG_MM, TAG_MM, fc="k", ec="none"))
        for r, row in enumerate(tag_bits(i)):
            for c, black in enumerate(row):
                if not black:
                    ax.add_patch(Rectangle((x0 + c * cell, y0 + r * cell), cell, cell, fc="w", ec="none"))
    h = PAGE_MM / 2
    for sx in (-1, 1):                        # corner ticks, 3 mm clear of the drawing area
        for sy in (-1, 1):
            ax.plot([sx * (h + 3), sx * (h + 8)], [sy * h] * 2, color="0.5", lw=0.6)
            ax.plot([sx * h] * 2, [sy * (h + 1.5), sy * (h + 4)], color="0.5", lw=0.6)
    for n, (x, y) in CROSSES.items():
        ax.plot([x - 4, x + 4], [y, y], "k", lw=0.6); ax.plot([x, x], [y - 4, y + 4], "k", lw=0.6)
        ax.text(x, y + 9, n, ha="center", va="center", fontsize=7)
    ax.plot([BAR_X, BAR_X], [-50, 50], "k", lw=0.8)
    for y in (-50, 50):
        ax.plot([BAR_X - 2, BAR_X + 2], [y, y], "k", lw=0.8)
    ax.text(BAR_X + 3, -30, "100 mm: measure me", rotation=90, ha="center", va="center", fontsize=6)
    ax.text(0, -101, "TOP OF THE DRAWING: this edge goes nearest the arm", ha="center", va="center", fontsize=8)
    ax.text(0, 101, "camera side", ha="center", va="center", fontsize=7, color="0.4")
    fig.savefig(path); plt.close(fig)


# -- finding the page in a picture
def find_tags(img, tags=None):
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = 3
    p.minMarkerPerimeterRate = 0.02
    corners, ids, _ = cv2.aruco.ArucoDetector(DICT, p).detectMarkers(img)
    return {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners) if int(i) in (tags or TAGS)}


def _project(par, mm, centre):
    """Sheet mm -> pixels: a flat-sheet perspective (8 numbers), then one number of lens bending."""
    H = np.append(par[:8], 1).reshape(3, 3)
    q = np.concatenate([mm / 100, np.ones((len(mm), 1))], 1) @ H.T
    u = q[:, :2] / q[:, 2:] * 100 + centre
    d = (u - centre) / 1000
    return centre + (u - centre) * (1 + par[8] * (d ** 2).sum(1, keepdims=True))


def fit(img, scale=1.0, min_tags=4, layout=None, size=None, spread=100):
    """Fit the sheet to every tag corner found. `scale` = measured length of the 100 mm bar / 100.
    layout, size: other tags than the printed sheet's (the iPad's). Returns (function mm -> pixels, info)."""
    from scipy.optimize import least_squares
    tags = find_tags(img, layout)
    if len(tags) < min_tags:
        raise RuntimeError(f"only {len(tags)} of the {len(layout or TAGS)} tags seen (need {min_tags}): is something in front of the sheet?")
    mm = np.concatenate([tag_corners(i, layout, size) * scale for i in tags])
    px = np.concatenate([tags[i] for i in tags]).astype(float)
    span = np.ptp(mm, axis=0)
    if span.min() < spread:
        raise RuntimeError("the tags seen are all on one side of the page: something hides the others")
    centre = np.array([img.shape[1], img.shape[0]]) / 2
    H0, _ = cv2.findHomography(mm / 100, (px - centre) / 100, cv2.RANSAC, 0.03)
    if H0 is None:
        raise RuntimeError("the tags do not fit a flat sheet")
    prior = 0.15 if len(tags) >= 6 else 0.02          # few tags cannot measure the lens: hold its number near 0
    cost = lambda p: np.append((_project(p, mm, centre) - px).ravel(), p[8] / prior)
    r = least_squares(cost, np.append((H0 / H0[2, 2]).ravel()[:8], 0.0), loss="soft_l1", f_scale=0.5, x_scale="jac")
    e = np.linalg.norm(_project(r.x, mm, centre) - px, axis=1)
    info = dict(par=r.x.tolist(), centre=centre.tolist(), tags=len(tags), rms_px=float(np.sqrt((e ** 2).mean())), worst_px=float(e.max()), lens=float(r.x[8]))
    K = np.array([[FOCAL, 0, centre[0]], [0, FOCAL, centre[1]], [0, 0, 1.0]])
    good, rv, tv = cv2.solvePnP(np.c_[mm, 0 * mm[:, 0]], px, K, None)
    if good:                                          # rough: the lens is assumed, not measured
        R = cv2.Rodrigues(rv)[0]
        info["looks_down_deg"], info["distance_cm"] = round(float(np.rad2deg(np.arcsin(R[2, 2])))), round(float(np.linalg.norm(tv)) / 10)
    if info["rms_px"] > 1.5:
        raise RuntimeError(f"the tags do not fit a flat sheet: {info['rms_px']:.1f} px off. Is the paper curled or bent?")
    return (lambda m: _project(r.x, np.asarray(m, float).reshape(-1, 2), centre)), info


def even_light(g):
    """Divide by the paper's own brightness: the brightest thing within 5 mm of each point, smoothed."""
    k = max(3, int(round(g.shape[0] * 10 / PAGE_MM)) | 1)
    pad = k * 2
    b = cv2.copyMakeBorder(cv2.GaussianBlur(g, (0, 0), g.shape[0] / PAGE_MM * 0.5), pad, pad, pad, pad, cv2.BORDER_REFLECT)
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    b = cv2.GaussianBlur(b, (0, 0), k / 2)[pad:-pad, pad:-pad]
    return np.clip(PAPER * g / np.maximum(b, 1e-3), 0, 1)


def flatten(img, size=224, scale=1.0, light=True):
    """BGR or grey picture -> (size, size) float page, info."""
    f, info = fit(img, scale)
    g = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img).astype(np.float32) / 255
    over = 2                                          # average 2 x 2 samples per output pixel
    u = ((np.arange(size * over) + 0.5) / (size * over) - 0.5) * PAGE_MM
    m = f(np.stack(np.meshgrid(u, u), -1).reshape(-1, 2)).astype(np.float32).reshape(size * over, size * over, 2)
    if m.min() < 0 or (m[..., 0] > g.shape[1] - 1).any() or (m[..., 1] > g.shape[0] - 1).any():
        raise RuntimeError("part of the page is outside the picture: move the camera")
    out = cv2.remap(g, m[..., 0], m[..., 1], cv2.INTER_CUBIC)
    out = cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA).clip(0, 1)
    return (even_light(out) if light else out), info


def save(page, path):
    cv2.imwrite(str(path), np.round(page * 255).astype(np.uint8))


# -- the camera
class View:
    """A camera on the far side of the page from the arm, looking at the page's middle. Units mm, sheet frame
    (x right, y towards the camera, z up). `bend` is lens bending (OpenCV's k1)."""

    def __init__(self, look_down=38.0, dist=780.0, focal=FOCAL, bend=0.0, turn=0.0, roll=0.0, size=(1280, 720), aim=(0, 0)):
        a, t = np.deg2rad(look_down), np.deg2rad(turn)
        self.pos = np.array([aim[0], aim[1], 0]) + dist * np.array([np.sin(t) * np.cos(a), np.cos(t) * np.cos(a), np.sin(a)])
        fwd = np.array([aim[0], aim[1], 0]) - self.pos; fwd /= np.linalg.norm(fwd)
        # the sheet frame (x right, y down the page, z up) is left-handed, hence the order of the crosses
        right = np.cross(np.array([0, 0, 1.0]), fwd)
        right = np.array([1.0, 0, 0]) if np.linalg.norm(right) < 1e-6 else right / np.linalg.norm(right)
        if right[0] < 0:
            right = -right
        down = np.cross(right, fwd)
        if down[1] < 0:
            down = -down
        c, s = np.cos(np.deg2rad(roll)), np.sin(np.deg2rad(roll))
        self.R = np.stack([c * right + s * down, -s * right + c * down, fwd])
        self.f, self.bend, self.size, self.centre = focal, bend, size, np.array(size) / 2.0

    def project(self, mm):
        mm = np.asarray(mm, float).reshape(-1, np.shape(mm)[-1])
        p = np.concatenate([mm, np.zeros((len(mm), 3 - mm.shape[1]))], 1) - self.pos
        q = p @ self.R.T
        d = q[:, :2] / q[:, 2:]
        return self.f * d * (1 + self.bend * (d ** 2).sum(1, keepdims=True)) + self.centre


def sheet_image(ppm=8):
    """The printed sheet as an array, 1 = white, `ppm` pixels per mm."""
    W, H = SHEET_MM
    im = np.full((round(H * ppm), round(W * ppm)), 1.0, np.float32)
    cell = TAG_MM / 6
    for i in TAGS:
        x0, y0 = tag_corners(i)[0] + [W / 2, H / 2]
        for r, row in enumerate(tag_bits(i)):
            for c, v in enumerate(row):
                if v:
                    im[round((y0 + r * cell) * ppm):round((y0 + (r + 1) * cell) * ppm), round((x0 + c * cell) * ppm):round((x0 + (c + 1) * cell) * ppm)] = 0.08
    return im


def draw_lines(im, lines, width=1.0, ink=0.12, ppm=8):
    """Polylines in page mm (0-120), drawn on a sheet_image."""
    off = np.array([(SHEET_MM[0] - PAGE_MM) / 2, (SHEET_MM[1] - PAGE_MM) / 2])
    for l in lines:
        p = np.round((np.asarray(l) + off) * ppm * 16 - 8).astype(np.int32)
        cv2.polylines(im, [p.reshape(-1, 1, 2)], False, float(ink), max(1, round(width * ppm)), cv2.LINE_AA, 4)
    return im


def shoot(sheet, view, rng=None, ppm=8, hide=None, over=4):
    """A synthetic camera picture of a sheet_image. The softness and the hard edge-sharpening follow this
    camera's own 1280 x 720 pictures of 21 Dec (edges one pixel wide with bright and dark halos)."""
    rng = rng or np.random.default_rng(0)
    w, h = view.size
    # pixel -> sheet mm: invert the view on a coarse grid of the sheet, then per pixel by Newton steps
    H, _ = cv2.findHomography(*(lambda m: (view.project(m).astype(np.float64), m))(
        np.stack(np.meshgrid(np.linspace(-140, 140, 9), np.linspace(-108, 108, 9)), -1).reshape(-1, 2).astype(np.float64)))
    ys, xs = np.mgrid[0:h * over, 0:w * over].astype(np.float32)
    uv = np.stack([(xs + 0.5) / over - 0.5, (ys + 0.5) / over - 0.5], -1).reshape(-1, 2)
    d = (uv - view.centre) / view.f                   # undo the lens bending
    for _ in range(3):
        und = d if _ == 0 else und
        und = d / (1 + view.bend * (und ** 2).sum(1, keepdims=True))
    ray = np.concatenate([und, np.ones((len(und), 1))], 1) @ view.R
    t = -view.pos[2] / np.where(ray[:, 2] < -1e-6, ray[:, 2], -1e-6)
    mm = (view.pos[:2] + ray[:, :2] * t[:, None]).astype(np.float32)
    mx = ((mm[:, 0] + SHEET_MM[0] / 2) * ppm - 0.5).reshape(h * over, w * over)
    my = ((mm[:, 1] + SHEET_MM[1] / 2) * ppm - 0.5).reshape(h * over, w * over)
    img = cv2.remap(sheet, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.45)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    gx, gy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    a = rng.uniform(-0.2, 0.2, 3)
    img = img * (0.8 + a[0] * gx + a[1] * gy + a[2] * gx * gy)       # lamp on one side
    sx, sy, r = rng.uniform(-0.3, 0.3), rng.uniform(-0.1, 0.3), 0.35
    img = img * (1 - 0.25 / (1 + np.exp(((gx - sx) ** 2 + (gy - sy) ** 2 * 0.6 - r ** 2) * 25)))   # soft shadow
    if hide is not None:                              # something dark in front (the arm)
        x0, y0, x1, y1 = hide; img[y0:y1, x0:x1] = 0.1
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.55)
    img = img + 0.8 * (img - cv2.GaussianBlur(img, (0, 0), 1.0))      # in-camera sharpening
    img = np.clip(img * 255 + rng.normal(0, 3.0, img.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1], 0)


def map_error(view, f):
    """mm between where a page point is and where the fit thinks it is, over the page."""
    u = np.linspace(-60, 60, 13)
    mm = np.stack(np.meshgrid(u, u), -1).reshape(-1, 2)
    e = f(mm) - view.project(mm)
    J = np.stack([(view.project(mm + d) - view.project(mm - d)) / 0.2 for d in (np.array([0.1, 0]), np.array([0, 0.1]))], -1)
    return np.linalg.norm(np.linalg.solve(J, e[..., None])[..., 0], axis=1)


def _patterns():
    """Test lines on the page (mm): single lines at four angles, and pairs with 1-3 mm of bare paper between."""
    singles = [((15, 12), (55, 12)), ((12, 20), (12, 60)), ((22, 20), (52, 50)), ((52, 20), (30, 58))]
    pairs = []
    for n, gap in enumerate((1.0, 1.5, 2.0, 3.0)):
        y = 14 + 11 * n
        pairs.append(("across", gap, ((70, y), (108, y)), ((70, y + 1 + gap), (108, y + 1 + gap))))
        x = 14 + 13 * n
        pairs.append(("away", gap, ((x, 72), (x, 108)), ((x + 1 + gap, 72), (x + 1 + gap, 108))))
    return singles, pairs


def line_quality(page):
    """From a flattened _patterns() page: position error of single lines (mm), how dark they come out
    (share of the real ink), and how clear the paper between two lines stays (0 = merged, 1 = clean)."""
    size = page.shape[0]
    s = size / PAGE_MM
    at = lambda p: cv2.remap(page.astype(np.float32), (p[:, 0] * s - 0.5).astype(np.float32)[None], (p[:, 1] * s - 0.5).astype(np.float32)[None], cv2.INTER_CUBIC)[0]
    singles, pairs = _patterns()
    err, dark = [], []
    for a, b in singles:
        a, b = np.array(a, float), np.array(b, float)
        d = (b - a) / np.linalg.norm(b - a); n = np.array([-d[1], d[0]])
        o = np.arange(-3, 3.01, 0.1)
        for t in np.linspace(4, np.linalg.norm(b - a) - 4, 12):
            v = np.clip(PAPER - at(a + d * t + n * o[:, None]), 0.08, None) - 0.08
            if v.sum() > 0:
                err.append(abs((v * o).sum() / v.sum())); dark.append(v.max() + 0.08)
    clear = {}
    for name, gap, l1, l2 in pairs:
        l1, l2 = np.array(l1, float), np.array(l2, float)
        d = (l1[1] - l1[0]) / np.linalg.norm(l1[1] - l1[0]); n = (l2[0] - l1[0]) / np.linalg.norm(l2[0] - l1[0])
        o = np.arange(-1, gap + 2.01, 0.1)
        prof = np.mean([at(l1[0] + d * t + n * o[:, None]) for t in np.linspace(6, 30, 25)], 0)
        i1, i2 = np.abs(o).argmin(), np.abs(o - 1 - gap).argmin()
        lo1, lo2 = prof[max(0, i1 - 5):i1 + 6].min(), prof[i2 - 5:i2 + 6].min()
        mid = prof[i1:i2 + 1].max()
        clear[name, gap] = float((mid - max(lo1, lo2)) / max(PAPER - max(lo1, lo2), 1e-3))
    return np.array(err), np.array(dark), clear


def test(out=None):
    rng = np.random.default_rng(1)
    singles, pairs = _patterns()
    sheet = draw_lines(sheet_image(), singles + [l for p in pairs for l in p[2:]])
    print("Flattening error over the page, 12 synthetic pictures per row (camera turned, rolled and bent at random):")
    print("  view                      tags hidden   median mm   95% mm   worst mm")
    for name, down, dist, hide in [("38 deg, 78 cm", 38, 780, 0), ("38 deg, 78 cm", 38, 780, 4), ("60 deg, 78 cm", 60, 780, 0)]:
        e = []
        for k in range(12):
            v = View(down, dist, bend=rng.uniform(-0.12, 0.12), turn=rng.uniform(-8, 8), roll=rng.uniform(-3, 3), aim=rng.uniform(-15, 15, 2))
            h = None
            if hide:                                  # the arm in front of the four tags along its side
                q = v.project(np.array([[-128, -98], [128, -98], [128, -64], [-128, -64]]))
                h = [int(q[:, 0].min()), int(q[:, 1].min()), int(q[:, 0].max()), int(q[:, 1].max())]
            try:
                f, info = fit(shoot(sheet, v, rng, hide=h, over=3))
                e.append(map_error(v, f))
            except RuntimeError as ex:
                print("   failed:", ex)
        e = np.concatenate(e)
        print(f"  {name:24s}  {hide:9d}   {np.median(e):9.2f}  {np.percentile(e, 95):7.2f}  {e.max():8.2f}")
    print("\n1 mm pen lines after flattening to 448 px. 'clear' = how white the paper between two lines stays")
    print("  view            px per mm      line position     darkness   clear gap, lines across the picture   lines going away")
    print("                 across  away    median   95%      kept       1.0   1.5   2.0   3.0 mm              1.0   1.5   2.0   3.0 mm")
    for down, dist in [(38, 780), (50, 780), (60, 780), (75, 780), (90, 780), (38, 600), (60, 600), (75, 600)]:
        E, D, C = [], [], []
        for k in range(3):
            v = View(down, dist, bend=rng.uniform(-0.1, 0.1), turn=rng.uniform(-6, 6), aim=rng.uniform(-10, 10, 2))
            page, info = flatten(shoot(sheet, v, rng, over=3), 448)
            e, d, c = line_quality(page); E.append(e); D.append(d); C.append(c)
            if out is not None and k == 0 and dist == 780 and down in (38, 60):
                save(page, Path(out) / f"flat_{down}deg.png")
        a = View(down, dist).project(np.array([[0, 0], [1, 0], [0, 1.0]]))
        c = {q: np.mean([x[q] for x in C]) for q in C[0]}
        row = lambda n: "  ".join(f"{100 * c[n, g]:3.0f}%" for g in (1.0, 1.5, 2.0, 3.0))
        E, D = np.concatenate(E), np.concatenate(D)
        print(f"  {down} deg, {dist // 10} cm   {np.linalg.norm(a[1] - a[0]):5.2f} {np.linalg.norm(a[2] - a[0]):5.2f}   "
              f"{np.median(E):6.2f} {np.percentile(E, 95):6.2f}     {100 * np.median(D) / (PAPER * (1 - 0.12)):3.0f}%       {row('across')}            {row('away')}")


class Camera:
    """The scene camera, found by name and kept open. Open it only with permission."""

    def __init__(self, scale=1.0, size=224):
        import importlib.util
        spec = importlib.util.spec_from_file_location("gd_snap", HERE.parents[1] / "geometry_dash" / "snap.py")
        snap = importlib.util.module_from_spec(spec); spec.loader.exec_module(snap)
        index = snap.camera_indices().get("scene")
        if index is None:
            raise RuntimeError("the scene camera is not connected")
        self.scale, self.size = scale, size
        self.cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        for _ in range(25):                           # let the exposure settle
            self.cap.read()

    def page(self, path):
        """Throw away what was waiting, average eight frames, flatten, save the page and the raw picture."""
        frames = []
        for k in range(18):
            ok, f = self.cap.read()
            if ok and k >= 5 and len(frames) < 8:
                frames.append(f.astype(np.float32))
        if not frames or frames[0].shape[:2] != (720, 1280):
            raise RuntimeError("no 1280 x 720 picture from the scene camera")
        img = np.round(np.mean(frames, 0)).astype(np.uint8)
        path = Path(path)
        cv2.imwrite(str(path.with_suffix(".raw.jpg")), img)
        page, info = flatten(img, self.size, self.scale)
        save(page, path)
        return page, info

    def close(self):
        self.cap.release()


def main():
    sys.dont_write_bytecode = True
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pdf", "flatten", "test", "take"])
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--bar", type=float, default=100.0, help="measured length of the printed 100 mm bar, mm")
    ap.add_argument("--i-may-use-the-camera", action="store_true")
    a = ap.parse_args()
    if a.cmd == "pdf":
        write_pdf(a.paths[0] if a.paths else HERE / "sheet.pdf"); print("Written. Print at 100 % (actual size), landscape.")
    elif a.cmd == "test":
        test(a.paths[0] if a.paths else None)
    elif a.cmd == "flatten":
        page, info = flatten(cv2.imread(a.paths[0]), a.size, a.bar / 100); save(page, a.paths[1]); print(info)
    else:
        if not a.i_may_use_the_camera:
            sys.exit("Not opening the camera without --i-may-use-the-camera.")
        cam = Camera(a.bar / 100, a.size)
        try:
            print(cam.page(a.paths[0])[1])
        finally:
            cam.close()


if __name__ == "__main__":
    main()
