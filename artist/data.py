"""ControlSketch -> photo + (32, 4, 2) strokes in page fractions, the format fixed by ../sim.py.

Convert once, then train from plain arrays:
  python -I data.py prepare --src train.tar.gz --out DIR [--classes cat,dog]
  python -I data.py sheet   --data DIR --out samples.png

A source file is one .npz with a 512 px JPEG, an object mask and an SVG of 32 cubic paths. They are
untrusted downloads: numpy is told not to unpickle and the SVG is read with a regular expression.
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import io
import json
import math
import re
import tarfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

N_STROKES, CANVAS, STORE = 32, 512, 256
MARGIN = 0.04  # keep ink 4.8 mm from the page edge
_num = r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
PATH = re.compile(rf'<path d="M {_num} {_num} C ' + " ".join([_num] * 6) + '"')
_t = np.linspace(0, 1, 40)
BASIS = np.stack([(1 - _t) ** 3, 3 * _t * (1 - _t) ** 2, 3 * _t ** 2 * (1 - _t), _t ** 3]).astype(np.float32)


def curve(ctrl):
    """(..., 4, 2) control points -> (..., 40, 2) points. numpy or torch."""
    if isinstance(ctrl, torch.Tensor):
        return torch.einsum("...kd,kt->...td", ctrl, torch.from_numpy(BASIS).to(ctrl))
    return np.einsum("...kd,kt->...td", ctrl, BASIS)


def length(ctrl):
    return np.linalg.norm(np.diff(curve(ctrl), axis=-2), axis=-1).sum(-1)


# ---------------------------------------------------------------- reading
def parse_svg(svg):
    c = np.array(PATH.findall(svg), np.float64)
    if c.shape != (N_STROKES, 8) or not np.isfinite(c).all():
        raise ValueError(f"expected 32 cubic paths, got {c.shape}")
    return (c.reshape(N_STROKES, 4, 2) / CANVAS).astype(np.float32)


def read_npz(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as d:
        img = cv2.imdecode(np.frombuffer(bytes(d["image"]), np.uint8), cv2.IMREAD_COLOR)
        return img[..., ::-1], (d["mask"] > 0).astype(np.uint8), parse_svg(str(d["svg_32s"]))


def iter_files(src):
    """(class, name, bytes) from a .tar.gz, read as a stream so it is never unpacked, or a folder."""
    src = Path(src)
    if src.is_dir():
        for p in sorted(src.rglob("*.npz")):
            yield p.parent.name, p.stem, p.read_bytes
        return
    with tarfile.open(src, "r|gz") as t:
        for m in t:
            if m.isfile() and m.name.endswith(".npz") and m.size < 20e6:
                yield Path(m.name).parent.name, Path(m.name).stem, t.extractfile(m).read


# ---------------------------------------------------------------- cleaning
def subcurve(c, a, b):
    """The exact cubic for the part of c between parameters a and b."""
    def bloss(u, v, w):
        p = c
        for s in (u, v, w):
            p = (1 - s) * p[:-1] + s * p[1:]
        return p[0]
    return np.stack([bloss(a, a, a), bloss(a, a, b), bloss(a, b, b), bloss(b, b, b)])


def trim(ctrl, lo=MARGIN, hi=1 - MARGIN, min_len=0.012):
    """Cut strokes at the page margin and keep the longest piece inside. Strokes left shorter than
    1.4 mm are dropped and replaced by cutting the longest stroke in two, which leaves the picture
    the same and the count at 32."""
    n, u = len(ctrl), np.linspace(0, 1, 129)
    B = np.stack([(1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u ** 2 * (1 - u), u ** 3])
    keep = []
    for c in ctrl.astype(np.float64):
        p = np.einsum("kd,kt->td", c, B)
        ok = np.r_[False, ((p >= lo) & (p <= hi)).all(-1), False].astype(int)
        s, e = np.flatnonzero(np.diff(ok) == 1), np.flatnonzero(np.diff(ok) == -1) - 1
        if len(s) == 0:
            continue
        seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        i = np.argmax(seg[e] - seg[s])
        if seg[e[i]] - seg[s[i]] >= min_len:
            keep.append(c if e[i] - s[i] == 128 else subcurve(c, u[s[i]], u[e[i]]))
    if not keep:
        raise ValueError("no ink inside the page")
    while len(keep) < n:
        i = int(np.argmax([length(c) for c in keep]))
        c = keep.pop(i)
        keep += [subcurve(c, 0, 0.5), subcurve(c, 0.5, 1)]
    return np.stack(keep).astype(np.float32)


# ---------------------------------------------------------------- drawing order
def contour_distance(mask, size=128):
    """Distance from every cell to the object's outline, in page units. The photo's own border does
    not count as outline."""
    m = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA if mask.shape[0] > size else 0)
    m = (m > 0).astype(np.uint8)
    edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    edge[:2] = edge[-2:] = 0
    edge[:, :2] = edge[:, -2:] = 0
    if not edge.any():
        return np.ones((size, size), np.float32)
    return cv2.distanceTransform(1 - edge, cv2.DIST_L2, 5) / size


def draw_order(ctrl, mask, near=0.025, covered=0.02, outline=2.0):
    """Greedy: next comes the stroke that adds the most new line, where line within 3 mm of the
    outline counts three times (1 + outline) and line within 2.4 mm of ink already drawn counts
    nothing. Gives the silhouette first, then big inner shapes, then details and doubled lines."""
    p = curve(ctrl)
    dist = contour_distance(mask)
    ij = (p * dist.shape[0]).astype(int).clip(0, dist.shape[0] - 1)
    step = np.linalg.norm(np.diff(p, axis=1), axis=-1)
    step = (np.pad(step, ((0, 0), (1, 0))) + np.pad(step, ((0, 0), (0, 1)))) / 2
    w = step * (1 + outline * (dist[ij[..., 1], ij[..., 0]] < near))
    d = np.linalg.norm(p[:, :, None, None] - p[None, None], axis=-1).min(-1)  # stroke i point -> stroke j
    left, order = np.ones(w.shape, bool), []
    for _ in range(len(ctrl)):
        gain = (w * left).sum(1) + 1e-3 * w.sum(1)
        gain[order] = -1
        i = int(gain.argmax())
        order.append(i)
        left &= d[:, :, i] > covered
    return np.array(order)


def direct(ctrl):
    """A stroke drawn backwards looks the same, so fix one direction: start at the end nearer the
    top left, where sim.py's arm arrives from. Leaves the model one right answer, not two."""
    flip = ctrl[..., 0, :].sum(-1) > ctrl[..., 3, :].sum(-1)
    return torch.where(flip[..., None, None], ctrl.flip(-2), ctrl)


# ---------------------------------------------------------------- prepared set
def prepare(src, out, classes=None, limit=None, order=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta, strokes, bad = [], [], []
    with open(out / "images.u8", "wb") as fi, open(out / "masks.u8", "wb") as fm:
        count = {}
        for s in src:
            for cls, name, read in iter_files(s):
                if (classes and cls not in classes) or (limit and count.get(cls, 0) >= limit):
                    continue
                try:
                    img, mask, ctrl = read_npz(read())
                    ctrl = trim(ctrl)
                    if order:
                        ctrl = ctrl[draw_order(ctrl, mask)]
                except (ValueError, KeyError, AttributeError, TypeError, zipfile.BadZipFile, cv2.error) as e:
                    bad.append([name, repr(e)[:120]])
                    continue
                fi.write(np.ascontiguousarray(cv2.resize(img, (STORE, STORE), interpolation=cv2.INTER_AREA)).tobytes())
                fm.write(np.packbits(cv2.resize(mask, (STORE, STORE), interpolation=cv2.INTER_AREA) > 0).tobytes())
                strokes.append(ctrl)
                meta.append([cls, name])
                count[cls] = count.get(cls, 0) + 1
    np.save(out / "strokes.npy", direct(torch.from_numpy(np.stack(strokes))).numpy())
    (out / "meta.json").write_text(json.dumps({"items": meta, "bad": bad, "count": count}))
    print(f"{len(meta)} samples {count}, {len(bad)} rejected {bad[:3]}")


class Sketches:
    """A prepared folder held in memory as uint8 (0.2 MB a sample); batches are made on the device."""

    def __init__(self, root, device="cpu", index=None):
        root = Path(root)
        self.items = json.loads((root / "meta.json").read_text())["items"]
        n, idx = len(self.items), slice(None) if index is None else np.asarray(index)
        img = np.memmap(root / "images.u8", np.uint8, "r").reshape(n, STORE, STORE, 3)[idx]
        mask = np.memmap(root / "masks.u8", np.uint8, "r").reshape(n, -1)[idx]
        self.items = self.items[idx] if index is None else [self.items[i] for i in idx]
        self.img = torch.from_numpy(np.array(img)).to(device)
        self.mask = torch.from_numpy(np.array(mask)).to(device)
        self.ctrl = torch.from_numpy(np.load(root / "strokes.npy")[idx]).to(device)
        self.device = device

    def __len__(self):
        return len(self.ctrl)

    def batch(self, i, augment=False, size=224):
        """-> images (B, 3, size, size) in 0-1, strokes (B, 32, 4, 2)."""
        img = self.img[i].permute(0, 3, 1, 2).float() / 255
        bits = 2 ** torch.arange(7, -1, -1, device=self.device, dtype=torch.uint8)
        mask = (self.mask[i][..., None].bitwise_and(bits) > 0).view(len(i), 1, STORE, STORE).float()
        ctrl = self.ctrl[i]
        if augment:
            return augment_batch(img, mask, ctrl, size)
        return F.interpolate(img, (size, size), mode="bilinear", antialias=False), ctrl


# ---------------------------------------------------------------- augmentation
def clutter(B, size, dev):
    """Smooth random colour fields, a stand-in for the messy rooms and gardens behind real pets."""
    out = torch.rand(B, 3, 1, 1, device=dev).expand(B, 3, size, size)
    for g in (3, 7, 16, 40):
        amp = 0.45 * torch.rand(B, 1, 1, 1, device=dev)
        tint = 0.4 + 0.6 * torch.rand(B, 3, 1, 1, device=dev)
        n = torch.randn(B, 1, g, g, device=dev) + 0.4 * torch.randn(B, 3, g, g, device=dev)
        out = out + amp * tint * F.interpolate(n, (size, size), mode="bicubic", align_corners=False)
    return out.clamp(0, 1)


def augment_batch(img, mask, ctrl, size):
    """Mirror, turn, scale and shift photo and strokes together, swap the background, change colours.
    The photos are SDXL pictures on plain backdrops or empty landscapes, so without the background
    swap a model has never seen a real room or garden. Small animals get a cramped face, so the
    drawing is enlarged to fill 65-100% of the page (at most 1.8 times)."""
    B, dev = len(img), img.device
    r = lambda *s: torch.rand(*s, device=dev)
    # strokes: page -> page
    c = ctrl - 0.5
    flip = torch.where(r(B) < 0.5, -1.0, 1.0)
    ang, s = math.radians(10) * (2 * r(B) - 1), 0.65 + 0.35 * r(B)
    cos, sin = torch.cos(ang), torch.sin(ang)
    R = torch.stack([torch.stack([cos * flip, -sin], -1), torch.stack([sin * flip, cos], -1)], -2)  # B,2,2
    c = torch.einsum("bij,bnkj->bnki", R, c)
    p = curve(c).flatten(1, 2)
    lo, hi = p.amin(1), p.amax(1)
    s = (s * (1 - 2 * MARGIN) / (hi - lo).amax(-1)).clamp(max=1.8)
    lo, hi = lo * s[:, None], hi * s[:, None]
    room0, room1 = MARGIN - 0.5 - lo, 0.5 - MARGIN - hi           # shift allowed, (B, 2) each
    shift = room0 + (room1 - room0) * r(B, 2)
    c = c * s[:, None, None, None] + shift[:, None, None] + 0.5
    # photo: the inverse map tells which source pixel each output pixel comes from
    inv = R.transpose(1, 2) / s[:, None, None]                    # R is orthogonal
    th = torch.cat([inv, -(inv @ (2 * shift)[..., None])], -1)
    grid = F.affine_grid(th, (B, 3, size, size), align_corners=False)
    x = F.grid_sample(img, grid, padding_mode="border", align_corners=False)
    m = F.grid_sample(mask, grid, padding_mode="zeros", align_corners=False)
    # background: 30% as it is, 20% flat colour, 50% clutter
    pick = r(B, 1, 1, 1)
    bg = torch.where(pick < 0.5, r(B, 3, 1, 1).expand_as(x), clutter(B, size, dev))
    m = (F.avg_pool2d(m, 3, 1, 1) * 1.5 - 0.25).clamp(0, 1)
    x = torch.where(pick < 0.3, x, x * m + bg * (1 - m))
    # colours
    x = x * (0.7 + 0.6 * r(B, 1, 1, 1)) * (0.9 + 0.2 * r(B, 3, 1, 1))
    mean = x.mean((2, 3), keepdim=True)
    x = mean + (x - mean) * (0.7 + 0.6 * r(B, 1, 1, 1))
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * torch.where(r(B, 1, 1, 1) < 0.15, 0.0, 1.0)
    x = x + 0.03 * r(B, 1, 1, 1) * torch.randn_like(x)
    return x.clamp(0, 1), direct(c)


# ---------------------------------------------------------------- pictures
@functools.cache
def shared_sim():
    """../sim.py, loaded by path: putting that folder on sys.path would let its model.py shadow ours."""
    spec = importlib.util.spec_from_file_location("sim", Path(__file__).resolve().parents[1] / "sim.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def draw(ctrl, size=224, width_mm=1.0):
    """(N, 4, 2) strokes -> white page with black lines, uint8, using the shared renderer."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"  # 40 times faster there, at most 1 grey level different
    page = 1 - shared_sim().ideal(torch.as_tensor(ctrl, dtype=torch.float32).to(dev), size, width_mm).amax(0)
    return (page.cpu().numpy() * 255).astype(np.uint8)


def overlay(img, ctrl, color=(230, 0, 60)):
    out = np.ascontiguousarray(img).copy()
    for c in curve(np.asarray(ctrl)):
        cv2.polylines(out, [np.round(c * out.shape[0] * 16).astype(np.int32)], False, color, 2, cv2.LINE_AA, 4)
    return out


def sheet(data, out, n=12, seed=0, size=240):
    """Rows of photo | photo with strokes on top | first 8 strokes | all 32 strokes."""
    items = json.loads((Path(data) / "meta.json").read_text())["items"]
    idx = np.sort(np.random.default_rng(seed).choice(len(items), n, replace=False))
    d, cells = Sketches(data, index=idx), []
    for i in range(n):
        img, c = cv2.resize(d.img[i].numpy(), (size, size)), d.ctrl[i].numpy()
        gray = lambda k: cv2.cvtColor(draw(c[:k], size), cv2.COLOR_GRAY2RGB)
        cell = np.concatenate([img, overlay(img, c), gray(8), gray(32)], 1)
        cv2.putText(cell, d.items[i][1], (6, 16), 0, 0.45, (0, 90, 200), 1, cv2.LINE_AA)
        cells.append(cv2.copyMakeBorder(cell, 0, 4, 0, 8, cv2.BORDER_CONSTANT, value=(200, 200, 200)))
    half = (n + 1) // 2
    cols = [np.concatenate(cells[k:k + half], 0) for k in range(0, n, half)]
    cv2.imwrite(str(out), np.concatenate(cols, 1)[..., ::-1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["prepare", "sheet"])
    ap.add_argument("--src", nargs="+")
    ap.add_argument("--data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", help="comma list; default all")
    ap.add_argument("--limit", type=int, help="at most this many per class")
    ap.add_argument("--native-order", action="store_true", help="keep the file's stroke order")
    a = ap.parse_args()
    if a.what == "prepare":
        prepare(a.src, a.out, a.classes and set(a.classes.split(",")), a.limit, not a.native_order)
    else:
        sheet(a.data, a.out)
