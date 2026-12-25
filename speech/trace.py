"""Line drawing -> at most 32 pen strokes, in the format of FORMAT.md.

    python trace.py pictures  FOLDER --out SET          # FOLDER has pictures and items.jsonl
    python trace.py quickdraw --out SET --per-animal 1000
    python trace.py sheet     FOLDER --out sheet.png    # picture | strokes | strokes over picture; also takes a SET

How a picture is read: threshold, thin the lines to one pixel, cut them into pieces at the junctions, join
the pieces that run straight on, then fit cubics. Which cubics is one sum over the whole drawing: every
stroke costs a fixed price, every millimetre of error costs something, and leaving a line out costs most.
The price goes up until 32 strokes are enough, so lines first get simpler and only then go missing.
Everything is in millimetres on the page until the last step.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import http.client
import importlib.util
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from skimage.morphology import skeletonize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from animals import ANIMALS, UNSEEN, article  # noqa: E402

_spec = importlib.util.spec_from_file_location("artist_data", HERE.parent / "artist" / "data.py")
D = importlib.util.module_from_spec(_spec)  # by path: "data" is too common a name to put on sys.path
_spec.loader.exec_module(D)

N = D.N_STROKES
PX = 5                          # working pixels per mm
FILL = 0.885                    # the drawing's longer side, as a share of the page
MIN_LEN, MIN_SIZE = 8.1, 5.15   # FORMAT.md says 8 and 5 mm; the rest is for rounding
STEP = 0.5                      # mm between points of a path
GAP = 3.0                       # two edges closer than this are one line
SHORT = 4.5                     # mm; shorter lines are left out, up to 8 mm they are lengthened
PRICE = 3.0                     # of a stroke, in mm^3: 30 mm of line with 0.3 mm of error costs the same
MISS = 10.0                     # price of a mm of line left out, as if it were drawn 3 mm off
DEAR = 60.0                     # when 32 strokes are only enough at a higher price than this, the drawing is thrown away
COVERED = 0.85                  # and also when less of its lines than this is left
STRIPED = {"zebra": 130.0, "tiger": 130.0}   # DEAR for these: with a few stripes left out they are still themselves
MAX_RANK = 3                       # the right animal must be among the 3 of 120 that fit a picture best
TWO_HEADS = 0.5                     # see eyes_apart
FACES = ("legs", "small", "climb", "bird", "stand", "crawl", "shore")   # kinds of animals.py with one face and no eye-like spots
QUICKDRAW = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"
CATEGORIES = "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
RENAMED = {"turtle": "sea turtle"}  # ours: theirs


# ---------------------------------------------------------------- paths: (k, 2) points in mm
def path_length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def even(p, step=STEP):
    """The same line with evenly spaced points."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    keep = np.r_[True, np.diff(s) > 1e-9]
    p, s = p[keep], s[keep]
    if len(p) < 2:
        return np.repeat(p[:1], 2, 0)
    u = np.linspace(0, s[-1], max(2, int(round(s[-1] / step)) + 1))
    return np.stack([np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])], 1)


def closed(p):
    return len(p) > 3 and np.abs(p[0] - p[-1]).max() < 1e-6


def smooth(p, sigma=1.2):
    """Takes the pixel steps out. Ends stay where they are."""
    if closed(p):
        q = gaussian_filter1d(p[:-1], sigma, axis=0, mode="wrap")
        return np.vstack([q, q[:1]])
    k = min(6, len(p) - 1)
    q = np.vstack([2 * p[0] - p[k:0:-1], p, 2 * p[-1] - p[-2:-k - 2:-1]])
    return gaussian_filter1d(q, sigma, axis=0)[k:-k]


def turning(p, k=5):
    """How far the line turns at each point, in degrees, looking 2.5 mm back and ahead."""
    out = np.zeros(len(p))
    if len(p) > 2 * k:
        a, b = p[k:-k] - p[:-2 * k], p[2 * k:] - p[k:-k]
        out[k:-k] = np.degrees(np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))))
    return out


def corners(p, least=50):
    a = turning(p)
    i = np.flatnonzero(a > least)
    return [int(j) for j in i if a[j] >= a[max(0, j - 5):j + 6].max()]


def restart(p):
    """A closed path may start anywhere: take its sharpest corner, or the point nearest the top left."""
    q = p[:-1]
    a = turning(np.vstack([q[-5:], q, q[:5]]))[5:-5] if len(q) > 12 else np.zeros(len(q))
    i = int(a.argmax()) if a.max() > 50 else int(q.sum(1).argmin())
    return np.vstack([q[i:], q[:i + 1]])


# ---------------------------------------------------------------- picture -> ink
def read_ink(gray):
    """uint8 picture -> True where there is line, at most 1024 px wide. Copes with grey lines and uneven paper."""
    g = np.asarray(gray)
    if g.ndim == 3:
        g = cv2.cvtColor(g[..., :3], cv2.COLOR_BGR2GRAY)
    if g.dtype != np.uint8 or min(g.shape) < 32:
        raise ValueError("not a picture")
    if max(g.shape) > 1024:
        s = 1024 / max(g.shape)
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    size = max(g.shape)
    small = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = max(3, size // 80) | 1
    paper = cv2.GaussianBlur(cv2.dilate(small, np.ones((k, k), np.uint8)), (0, 0), k).astype(np.float32)
    paper = np.maximum(paper, 0.75 * np.percentile(small, 90))  # so a big black area is not taken for dark paper
    paper = cv2.resize(paper, g.shape[::-1], interpolation=cv2.INTER_LINEAR)
    dark = 1 - cv2.GaussianBlur(g, (0, 0), 0.7 * size / 1024 + 0.1).astype(np.float32) / np.maximum(paper, 1)
    peak = np.sort(dark[::2, ::2], axis=None)[-max(8, dark.size // 1200):].mean()
    if np.percentile(small, 90) < 60:
        raise ValueError("mostly filled")
    if peak < 0.25:
        raise ValueError("blank")
    ink = dark > 0.32 * peak                        # low, so that thin and grey lines stay whole
    if ink.mean() < 5e-4:
        raise ValueError("blank")
    near = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if ((dark > 0.12 * peak) & ~near).mean() > 0.06:
        raise ValueError("shaded")
    return ink


def place(ink, size):
    """Crop to the drawing and enlarge or shrink it to its place on the page -> page raster, scale, shift."""
    h, w = ink.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    big = np.flatnonzero(np.maximum(st[1:, 2], st[1:, 3]) > 0.015 * max(h, w)) + 1
    if len(big) == 0:
        raise ValueError("blank")
    x0, y0 = st[big, 0].min(), st[big, 1].min()
    x1, y1 = (st[big, 0] + st[big, 2]).max(), (st[big, 1] + st[big, 3]).max()
    if max(x1 - x0, y1 - y0) < 0.15 * max(h, w):
        raise ValueError("blank")
    e = max(2, max(h, w) // 100)
    rim = np.concatenate([ink[:e].any(0), ink[:, -e:].any(1), ink[-e:].any(0)[::-1], ink[:, :e].any(1)[::-1]])
    if np.count_nonzero(np.diff(np.r_[rim[-1], rim].astype(int)) == 1) + (rim.mean() > 0.05) > 1:
        raise ValueError("runs off the picture")
    for i in big:
        bw, bh, area = st[i, 2], st[i, 3], st[i, 4]
        if bw * bh > 0.3 * h * w:   # a frame has nearly all its ink along the sides of its box
            box = lab[st[i, 1]:st[i, 1] + bh, st[i, 0]:st[i, 0] + bw] == i
            m = max(2, int(0.03 * min(bw, bh)))
            if box[m:-m, m:-m].sum() < 0.25 * area:
                raise ValueError("frame")
    s = FILL * size / max(x1 - x0, y1 - y0)          # mm per picture pixel
    shift = np.array([size - s * (x0 + x1), size - s * (y0 + y1)]) / 2
    crop = (ink[y0:y1, x0:x1] * 255).astype(np.uint8)
    cw, ch = max(1, round((x1 - x0) * s * PX)), max(1, round((y1 - y0) * s * PX))
    crop = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_AREA if s * PX < 1 else cv2.INTER_LINEAR)
    page = np.zeros((int(size * PX), int(size * PX)), np.uint8)
    ax, ay = round((x0 * s + shift[0]) * PX), round((y0 * s + shift[1]) * PX)
    page[ay:ay + ch, ax:ax + cw] = crop > (90 if s * PX < 1 else 127)
    n, lab, st, _ = cv2.connectedComponentsWithStats(page, connectivity=8)
    speck = np.maximum(st[:, 2], st[:, 3]) < 0.9 * PX
    page[speck[lab]] = 0
    return page, s, shift


def disc(mm):
    r = max(1, int(round(mm * PX)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def silhouette(ink):
    """Everything the drawing encloses, after closing gaps of up to 3 mm in its outline."""
    fat = np.pad(cv2.dilate(ink, disc(1.5)), 2)
    outside = fat.copy()
    cv2.floodFill(outside, None, (0, 0), 1)
    solid = ((outside == 0) | (fat > 0)).astype(np.uint8)
    return cv2.erode(solid, disc(1.5))[2:-2, 2:-2]


def check_single(mask):
    """One animal, not two and not a sheet of poses. Parts of one open outline may lie some mm apart, so close
    neighbours only count as two when both are closed shapes."""
    for apart, full in ((1.0, 0.35), (4.0, 0.0)):
        cont, _ = cv2.findContours(cv2.dilate(mask, disc(apart)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        a = [(cv2.contourArea(cv2.convexHull(c)), cv2.contourArea(c)) for c in cont]
        if sum(h > 0.3 * max(a)[0] and f > full * h for h, f in a) > 1:
            raise ValueError("more than one object")


# ---------------------------------------------------------------- ink -> loops for eyes, paths for lines
def one_line(ink, width):
    """-> ink with small holes filled (the light in an eye, small rings), and the same with slits filled too, so that
    a line drawn as two edges is one."""
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, disc(0.6))
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - ink, connectivity=4)
    _, own, box, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    wide = [cv2.morphologyEx(1 - ink, cv2.MORPH_OPEN, disc(g / 2)) for g in (2.0, GAP)]
    kept = [np.bincount(lab[w > 0], minlength=n) for w in wide]
    dots, slits, m = ink.copy(), np.zeros_like(ink), int(min(1.2 * width + 0.5, 2) * PX)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if i == lab[0, 0]:
            continue
        ya, yb, xa, xb = max(0, y - m), y + h + m, max(0, x - m), x + w + m
        part = (lab[ya:yb, xa:xb] == i).astype(np.uint8)
        fill = area < 3 * PX * PX
        if not fill and area < 14 * PX * PX:
            band = (cv2.dilate(part, np.ones((2 * m + 1, 2 * m + 1), np.uint8)) - part) > 0
            ring = box[own[ya:yb, xa:xb][band].max()]  # the ink around it
            fill = ink[ya:yb, xa:xb][band].mean() > 0.8 or max(ring[2] - w, ring[3] - h) < (2 * width + 2) * PX
        long = int(area > 60 * PX * PX)  # only a long slit is a doubled line
        if fill:
            dots[ya:yb, xa:xb][part > 0] = 1
        elif kept[long][i] < 0.35 * area:
            slits[ya:yb, xa:xb][(part > 0) & (wide[long][ya:yb, xa:xb] == 0)] = 1
    return dots, dots | slits


def oval(e):
    """The outline of an eye, at least 5 mm across, from its top left once round."""
    u = np.linspace(0, 2 * np.pi, 97)[:-1]
    q = np.stack([max(e["a"], MIN_SIZE + 0.3) / 2 * np.cos(u), max(e["b"], MIN_SIZE + 0.3) / 2 * np.sin(u)], 1)
    c, s = math.cos(e["ang"]), math.sin(e["ang"])
    q = q @ np.array([[c, s], [-s, c]]) + e["mid"]
    q = np.roll(q, -int(q.sum(1).argmin()), 0)
    return even(np.vstack([q, q[:1]]))


def find_blobs(ink, raw, width, skel):
    """Solid parts -> eyes (centre, long and short side in mm, angle), outlines of larger ones, and the area they take.
    Thinning would turn them into a dot, and a face without eyes cannot be read."""
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 5) / PX
    core = max(0.8 * width, 0.95)
    region = cv2.morphologyEx(ink, cv2.MORPH_OPEN, disc(core))
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    for i in range(1, n):                           # dots standing alone may be smaller
        if max(st[i, 2], st[i, 3]) <= 6.5 * PX and st[i, 4] > 1.1 * PX * PX:
            region[lab == i] = 1
    n, lab, st, mid = cv2.connectedComponentsWithStats(region, connectivity=8)
    eyes, patches, taken = [], [], np.zeros_like(ink)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        part = lab[y:y + h, x:x + w] == i
        r = dist[y:y + h, x:x + w][part].max()
        mm2 = area / PX ** 2
        long = mm2 / (math.pi * r * r)
        if long > 3 and r < 2.6:
            continue                                # a thick line
        solid = raw[y:y + h, x:x + w][part].mean()
        box = np.pad(part.astype(np.uint8), 2)
        ring = cv2.dilate(box, np.ones((5, 5), np.uint8)) - box
        lines = cv2.connectedComponents(ring & np.pad(skel, 2)[y:y + h + 4, x:x + w + 4], connectivity=8)[0] - 1
        if lines > 1 and not (solid > 0.97 and r > 1.1 * width or solid > 0.75 and r > min(width + 1.2, 1.6 * width + 0.4) and long < 1.8):
            continue                                # the thick spot where lines meet, or a small gap between them
        if mm2 < 160 and long < (3 if mm2 < 65 else 2):
            yy, xx = np.nonzero(part)
            cov = np.cov(np.stack([xx, yy])) / PX ** 2 if len(xx) > 3 else np.eye(2) * 0.1
            val, vec = np.linalg.eigh(cov)
            a, b = 4 * np.sqrt(np.maximum(val[::-1], 1e-3))
            eyes.append(dict(mid=(mid[i] + 0.5) / PX, a=a, b=b, ang=math.atan2(vec[1, 1], vec[0, 1]), solid=float(solid)))
        else:
            inner = cv2.erode(np.pad(box, 4), disc(min(width / 2, r / 2)))
            for c in cv2.findContours(inner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
                c = (c[:, 0] - 6 + [x, y] + 0.5) / PX
                if len(c) > 10 and path_length(c) > 12:
                    patches.append(np.vstack([c, c[:1]]))
            taken[y:y + h, x:x + w][part] = 1
    return eyes, patches, cv2.dilate(taken, disc(0.4))


def spread(eyes):
    """Two loops of 5 mm must not cross: push equal ones apart, drop the smaller of unequal ones."""
    eyes = sorted(eyes, key=lambda e: -e["a"] * e["b"])
    out = []
    for e in eyes:
        ok = True
        for o in out:
            need = (max(e["a"], 5.5) + max(o["a"], 5.5)) / 2 + 0.3
            v = e["mid"] - o["mid"]
            d = float(np.hypot(*v))
            if d >= need:
                continue
            if d < 2 or e["a"] * e["b"] < 0.45 * o["a"] * o["b"] or need - d > 3:
                ok = False
                break
            v = v / d * (need - d) / 2
            e["mid"], o["mid"] = e["mid"] + v, o["mid"] - v
        if ok:
            out.append(e)
    return out


def graph(skel):
    """One-pixel lines -> edges [node, node, points in mm] and node positions. Node -1 is a free end."""
    pad = np.pad(skel, 1).astype(np.uint8)
    W, flat = pad.shape[1], pad.ravel()
    off = np.array([-W, -1, 1, W, -W - 1, -W + 1, W - 1, W + 1])
    idx = np.flatnonzero(flat)
    nb = flat[idx[:, None] + off] > 0
    deg = nb.sum(1)
    knot = np.zeros_like(flat)
    knot[idx[deg > 2]] = 1
    n, lab, _, mid = cv2.connectedComponentsWithStats(knot.reshape(pad.shape), connectivity=8)
    lab, mid = lab.ravel(), (mid[1:] - 0.5) / PX
    line, knots = {}, {}
    for i, m in zip(idx[deg <= 2].tolist(), nb[deg <= 2]):
        to = (i + off[m]).tolist()
        line[i] = [j for j in to if not knot[j]]
        knots[i] = [int(lab[j]) - 1 for j in to if knot[j]]
    edges, seen = [], set()
    starts = [i for i in line if len(line[i]) < 2]
    for i in starts + list(line):                   # what is left after the open ones are rings
        if i in seen:
            continue
        walk = [i]
        seen.add(i)
        while True:
            to = [j for j in line[walk[-1]] if j not in seen]
            if not to:
                break
            seen.add(to[0])
            walk.append(to[0])
        p = np.array(walk)
        p = np.stack([p % W - 0.5, p // W - 0.5], 1) / PX
        if len(walk) == 1:
            k = (knots[i] + [-1, -1])[:2]
        elif len(line[i]) == 2:
            p, k = np.vstack([p, p[:1]]), [-1, -1]
        else:
            k = [(knots[walk[0]] + [-1])[0], (knots[walk[-1]] + [-1])[0]]
        edges.append([k[0], k[1], p])
    return edges, mid


def tidy(edges, mid, width):
    """Thinning splits a crossing into two forks and leaves hairs: put forks together, take hairs off."""
    root = list(range(len(mid)))

    def find(i):
        while root[i] != i:
            i = root[i]
        return i
    size = lambda e: path_length(e[2]) + 0.2
    keep = []
    for e in sorted(edges, key=size):
        a, b = e[0], e[1]
        if a >= 0 and b >= 0 and find(a) != find(b) and size(e) < max(1.6 * width, 2.4):
            root[find(a)] = find(b)
        else:
            keep.append(e)
    groups = collections.defaultdict(list)
    for i in range(len(mid)):
        groups[find(i)].append(mid[i])
    pos = {i: np.mean(g, 0) for i, g in groups.items()}
    out = []
    for a, b, p in keep:
        a, b = (find(a) if a >= 0 else -1), (find(b) if b >= 0 else -1)
        L = path_length(p)
        if (a >= 0) != (b >= 0) and L < max(1.2 * width, 2.0):
            continue
        if a >= 0 and a == b and L < 7:
            continue
        p = np.vstack(([pos[a]] if a >= 0 else []) + [p] + ([pos[b]] if b >= 0 else []))
        out.append([a, b, p])
    return out


def heading(p, far=3.0, skip=0.7):
    """Direction in which the path leaves its first point, past the bend that thinning leaves at a junction."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    skip = min(skip, s[-1] / 3)
    v = p[min(np.searchsorted(s, far), len(p) - 1)] - p[min(np.searchsorted(s, skip), len(p) - 1)]
    return v / (np.hypot(*v) + 1e-9)


def join(edges):
    """At every junction the straightest pairs go on as one line. The ends left over are also joined two and
    two, as a corner: the fitting may still cut there, so this only adds a choice."""
    at = collections.defaultdict(list)
    for i, (a, b, p) in enumerate(edges):
        for side, k in ((0, a), (1, b)):
            if k >= 0:
                at[k].append(((i, side), heading(p if side == 0 else p[::-1])))
    partner = {}
    for ends in at.values():
        pairs = []
        for m in range(len(ends)):
            for n in range(m):
                bend = 180 - math.degrees(math.acos(float(np.clip(ends[m][1] @ ends[n][1], -1, 1))))
                pairs.append((bend + 200 * (ends[m][0][0] == ends[n][0][0]), ends[m][0], ends[n][0]))
        for bend, a, b in sorted(pairs):
            if a not in partner and b not in partner and (bend < 110 or bend >= 200):
                partner[a], partner[b] = b, a
    paths, seen = [], set()
    ends = [(i, s) for i in range(len(edges)) for s in (0, 1)]
    for start in [e for e in ends if e not in partner] + ends:
        if start[0] in seen:
            continue
        parts, now = [], start
        while now is not None and now[0] not in seen:
            seen.add(now[0])
            p = edges[now[0]][2]
            parts.append(p if now[1] == 0 else p[::-1])
            now = partner.get((now[0], 1 - now[1]))
        p = np.vstack(parts)
        if now is not None and len(p) > 3:          # came back to where it started
            p = np.vstack([p, p[:1]])
        paths.append(p)
    return paths


def bridge(paths, reach=3.0):
    """Join ends that face each other across a small gap in the line."""
    paths = [p for p in paths if len(p) > 1]
    while True:
        best = None
        ends = [(i, s, p[0] if s == 0 else p[-1], heading(p if s == 0 else p[::-1]))
                for i, p in enumerate(paths) if not closed(p) for s in (0, 1)]
        for m, (i, s, a, u) in enumerate(ends):
            for j, r, b, v in ends[:m]:
                g = b - a
                d = float(np.hypot(*g))
                if d > reach or (i == j and path_length(paths[i]) < 10):
                    continue
                if u @ v > 0.34 if d <= 0.8 else (g @ u > -0.7 * d or g @ v < 0.7 * d):
                    continue                        # ends that meet: no hairpin; a gap: both must point into it
                if best is None or d < best[0]:
                    best = (d, i, s, j, r)
        if best is None:
            return paths
        _, i, s, j, r = best
        if i == j:
            paths[i] = np.vstack([paths[i], paths[i][:1]])
            continue
        p = np.vstack([paths[i] if s == 1 else paths[i][::-1], paths[j] if r == 0 else paths[j][::-1]])
        paths = [q for k, q in enumerate(paths) if k not in (i, j)] + [p]


def undouble(paths, size, near=2.0):
    """Longest first, leave out the parts of a line that run beside one already kept."""
    k = 3                                           # pixels per mm; enough for this
    drawn = np.ones((int(size * k), int(size * k)), np.uint8)
    out = []
    for p in sorted(paths, key=path_length, reverse=True):
        p = even(p)
        if out:
            far = cv2.distanceTransform(drawn, cv2.DIST_L2, 5) / k
            ij = (p * k).astype(int).clip(0, len(drawn) - 1)
            beside = far[ij[:, 1], ij[:, 0]] < near
            runs = np.flatnonzero(np.diff(np.r_[0, beside.astype(int), 0]))
            cut = [(a, b) for a, b in zip(runs[::2], runs[1::2]) if (b - a) * STEP > 9 or b - a == len(p)]
            pieces, a0 = [], 0
            for a, b in cut + [(len(p), len(p))]:
                pieces.append(p[a0:a + 1])
                a0 = max(b - 1, 0)
        else:
            pieces = [p]
        for q in pieces:
            if len(q) > 3 and path_length(q) >= SHORT:
                out.append(q)
                cv2.polylines(drawn, [np.round(q * k).astype(np.int32)], False, 0)
    return out


# ---------------------------------------------------------------- paths -> cubics
def fit(P, rounds=3):
    """P (S, M, 2): points along S lines -> cubics with the same ends, mean and largest squared distance.
    Least squares; between rounds every point moves to the nearest place on the curve."""
    S, M, _ = P.shape
    t = np.tile(np.linspace(0, 1, M), (S, 1))
    a, b = P[:, :1], P[:, -1:]
    third = [(2 * a + b)[:, 0] / 3, (a + 2 * b)[:, 0] / 3]
    for k in range(rounds + 1):
        u = 1 - t
        B = np.stack([u ** 3, 3 * u * u * t, 3 * u * t * t, t ** 3], -1)
        R = P - B[..., :1] * a - B[..., 3:] * b
        tie = 1e-3                                  # a weak pull to the straight line keeps the solution defined
        a11, a22 = (B[..., 1] ** 2).sum(1) + tie, (B[..., 2] ** 2).sum(1) + tie
        a12 = (B[..., 1] * B[..., 2]).sum(1)
        r1 = np.einsum("sm,smd->sd", B[..., 1], R) + tie * third[0]
        r2 = np.einsum("sm,smd->sd", B[..., 2], R) + tie * third[1]
        det = (a11 * a22 - a12 ** 2)[:, None]
        p1 = (a22[:, None] * r1 - a12[:, None] * r2) / det
        p2 = (a11[:, None] * r2 - a12[:, None] * r1) / det
        C = np.stack([a[:, 0], p1, p2, b[:, 0]], 1)
        Q = np.einsum("smk,skd->smd", B, C)
        e = Q - P
        if k == rounds:
            break
        d1 = 3 * (u[..., None] ** 2 * (C[:, 1:2] - C[:, :1]) + 2 * (u * t)[..., None] * (C[:, 2:3] - C[:, 1:2]) + t[..., None] ** 2 * (C[:, 3:] - C[:, 2:3]))
        d2 = 6 * (u[..., None] * (C[:, 2:3] - 2 * C[:, 1:2] + C[:, :1]) + t[..., None] * (C[:, 3:] - 2 * C[:, 2:3] + C[:, 1:2]))
        s1 = (d1 * d1).sum(-1)
        den = s1 + (e * d2).sum(-1)
        den = np.where(den > 0.2 * s1, den, s1) + 1e-9
        t = np.maximum.accumulate((t - (e * d1).sum(-1) / den).clip(0, 1), 1)
        t[:, 0], t[:, -1] = 0, 1
    e2 = (e * e).sum(-1)
    return C, e2.mean(1), e2.max(1)


def along(p, i, j, m):
    """m points of path p between (fractional) indices i and j; i and j are arrays."""
    x = i[:, None] + (j - i)[:, None] * np.linspace(0, 1, m)
    k = np.minimum(x.astype(int), len(p) - 2)
    return p[k] + (x - k)[..., None] * (p[k + 1] - p[k])


def choose(paths, weight, rings, dear=DEAR):
    """The cheapest set of at most 32 strokes -> strokes in mm (M, 4, 2).
    Every path gets possible cuts at its corners and every 4 mm between them. All pieces between two cuts are
    fitted at once; then the best cuts of a path at a given price per stroke are found exactly. The last `rings`
    paths are eyes: two half circles each, or when strokes are short one loop, the same for both eyes."""
    work = []
    for k, p in enumerate(paths):
        c = [0] + [i for i in corners(p) if 6 < i < len(p) - 7] + [len(p) - 1]
        cuts = np.unique(np.concatenate([np.linspace(a, b, max(1, round((b - a) * STEP / 4)) + 1) for a, b in zip(c, c[1:])]).round().astype(int))
        if k >= len(paths) - rings:
            cuts = np.array([0, len(p) // 2, len(p) - 1])
        i, j = np.triu_indices(len(cuts), 1)
        L = (cuts[j] - cuts[i]) * STEP
        ok = ((L >= SHORT) & (L <= 130)) | ((i == 0) & (j == len(cuts) - 1))
        work.append((p, cuts, i[ok], j[ok], L[ok]))
    P = [along(p, cuts[i].astype(float), cuts[j].astype(float), 20) for p, cuts, i, j, _ in work]
    cost = []
    if work:
        C, mean, top = fit(np.concatenate(P))
        L = np.concatenate([w[4] for w in work])
        # the last term: a curve longer than its line runs past a sharp turn, which the points alone do not show
        cost = L * mean + 4 * top + 10 * np.maximum(0, top - 4) + 1.5 * np.maximum(0, MIN_LEN - L) + 5 * np.maximum(0, D.length(C) - L)
        cost = np.split(cost, np.cumsum([len(w[4]) for w in work])[:-1])
    tables = []
    for k, ((p, cuts, i, j, _), c) in enumerate(zip(work, cost)):
        T = np.full((len(cuts), len(cuts)), np.inf)
        T[i, j] = c
        if k >= len(work) - rings:
            T[0, -1] = max(T[0, -1], 12)
        tables.append(T)

    def best(T, price):
        m = len(T)
        v, back = np.full(m, np.inf), np.zeros(m, int)
        v[0] = 0
        for j in range(1, m):
            q = v[:j] + T[:j, j]
            back[j] = q.argmin()
            v[j] = q[back[j]] + price
        cut = [m - 1]
        while cut[-1] > 0:
            cut.append(int(back[cut[-1]]))
        return v[-1], cut[::-1]

    def plan(price):
        out = []
        for k, T in enumerate(tables):
            v, cut = best(T, price)
            if v < MISS * weight[k]:
                out.append((k, cut))
        return out, sum(len(c) - 1 for _, c in out)

    lines, n = plan(PRICE)
    price = PRICE
    if n > N:
        lo, hi = math.log(PRICE), math.log(1e5)
        for _ in range(14):
            m = (lo + hi) / 2
            got, n = plan(math.exp(m))
            if n <= N:
                hi, lines = m, got
            else:
                lo = m
        price = math.exp(hi)
    if price > dear:
        raise ValueError("too many lines")
    if not lines:
        raise ValueError("nothing left")
    i = [(k, a, b) for k, cut in lines for a, b in zip(cut, cut[1:])]
    P = [along(work[k][0], work[k][1][[a]].astype(float), work[k][1][[b]].astype(float), 40) for k, a, b in i]
    return fit(np.concatenate(P), 8)[0], np.array([k for k, _, _ in i]), price


# ---------------------------------------------------------------- limits, order, measurements
def finish(paths, loops, loop_weight, mask, original, ink, size, dear=DEAR):
    """paths and loops in mm -> the 32 slots and the measurements. original: (k, 2) points on the drawing's
    lines; ink: page raster of the drawing; mask: the filled drawing."""
    paths = [smooth(even(restart(p) if closed(p) else p)) for p in paths if path_length(p) >= SHORT]
    edge = D.contour_distance(mask, 240)
    weight, heads = [], [p.mean(0) for p, w in zip(loops, loop_weight) if w > 1e5]
    for p in paths:                                 # the outline and the face matter most
        ij = (p / size * 240).astype(int).clip(0, 239)
        face = min((np.linalg.norm(p - e, axis=1) for e in heads), key=np.min) < 12 if heads else np.zeros(1)
        weight.append(path_length(p) * (1 + (edge[ij[:, 1], ij[:, 0]] < 0.025).mean() + face.mean()))
    c, owner, price = choose(paths + loops, weight + loop_weight, len(loops), dear)
    p = D.curve(c).reshape(-1, 2)
    lo, hi = p.min(0), p.max(0)
    grow, mid = FILL * size / (hi - lo).max(), (lo + hi) / 2
    if not 0.8 < grow < 1.4:
        raise ValueError("too many lines")          # what was left out held the drawing's size
    c = (c - mid) * grow + size / 2
    for i in range(len(c)):                         # too short or too small to draw: enlarge around the middle
        q = D.curve(c[i])
        box = np.ptp(q, axis=0)
        f = max(1.0, MIN_LEN / D.length(c[i]), MIN_SIZE / (box.min() if (c[i, 0] == c[i, 3]).all() else box.max()))
        if f > 1:
            m = (q.min(0) + q.max(0)) / 2
            c[i] = (c[i] - m) * f + m
    p = D.curve(c)
    low, high = (D.MARGIN + 1e-3) * size, (1 - D.MARGIN - 1e-3) * size
    c += (np.maximum(low - p.min(1), 0) - np.maximum(p.max(1) - high, 0))[:, None]

    k = 4                                           # how much of the drawing is there, how much ink is not in it
    drawn = np.zeros((int(size * k),) * 2, np.uint8)
    dense = [D.curve(np.stack([D.subcurve(s, a, a + 0.25) for a in (0, 0.25, 0.5, 0.75)])).reshape(-1, 2) for s in c]
    for i in set(owner.tolist()):
        q = [np.round(dense[j] * k).astype(np.int32) for j in np.flatnonzero(owner == i)]
        cv2.polylines(drawn, q, False, 1)
        if i >= len(paths):                         # what lies inside an eye counts as drawn
            cv2.fillPoly(drawn, [np.vstack(q)], 1)
    far = cv2.distanceTransform(1 - drawn, cv2.DIST_L2, 5) / k
    o = (((original - mid) * grow + size / 2) * k).astype(int).clip(0, len(far) - 1)
    covered = float((far[o[:, 1], o[:, 0]] <= 2).mean())
    length = np.array([path_length(p) for p in paths + loops])
    kept = float(length[list(set(owner.tolist()))].sum() / length.sum())
    away = cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5) / PX * grow
    off = total = 0.0
    for q in dense:
        step = np.linalg.norm(np.diff(q, axis=0), axis=1)
        ij = (((q[1:] - size / 2) / grow + mid) * PX).astype(int).clip(0, len(ink) - 1)
        off, total = off + step[away[ij[:, 1], ij[:, 0]] > 2].sum(), total + step.sum()
    if covered < COVERED:
        raise ValueError("too many lines")

    A = np.array([[grow, 0, size / 2 - grow * mid[0]], [0, grow, size / 2 - grow * mid[1]]])
    A = A[:, :] * [[1, 1, 2], [1, 1, 2]]            # mm -> the mask's 2 px a mm
    A[:, :2] *= 2 / PX
    page_mask = cv2.warpAffine(mask, A, (int(size * 2),) * 2, flags=cv2.INTER_NEAREST)
    c = (c / size).astype(np.float32)
    c = D.direct(torch.from_numpy(c)).numpy()
    c = c[D.draw_order(c, page_mask)]
    out = np.zeros((N, 4, 2), np.float32)
    out[:len(c)] = c
    info = dict(covered=round(covered, 4), kept=round(kept, 4), price=round(price, 1), stray=round(float(off / total), 4), strokes=len(c), length_mm=round(float(total), 1),
                eyes=len(set(owner[owner >= len(paths)].tolist())), grow=grow, mid=mid)
    return out, len(c), info


def eye_weights(eyes):
    """How bad it is to lose each loop, in mm of line. The four most eye-like are never lost; when there are
    many alike (spots), the others count as their length."""
    like = [min(e["a"] * e["b"], 25) * e["solid"] * (e["b"] + 1) / (e["a"] + 1) for e in eyes]
    rank = np.argsort(np.argsort(-np.array(like))) if eyes else []
    return [1e6 if r < 4 else 0.8 * math.pi * max(e["a"], 5) for r, e in zip(rank, eyes)]


def eyes_apart(eyes, ink):
    """Largest sideways distance between two eyes of like size and height, as a share of the drawing's longer side. An animal with a
    head at each end, which FLUX draws now and then, has its eyes much further apart than any face. Height keeps out black hooves and tail tips."""
    w, most = max(cv2.boundingRect(ink)[2:]), 0.0
    for i, e in enumerate(eyes):
        for o in eyes[:i]:
            dx, dy = np.abs(e["mid"] - o["mid"])
            if 0.4 < e["a"] * e["b"] / (o["a"] * o["b"]) < 2.5 and dy < 0.35 * dx:
                most = max(most, float(dx) * PX / w)
    return round(most, 3)


def trace(gray, size_mm=120, dear=DEAR):
    """uint8 picture, dark lines on white -> (strokes (32, 4, 2) float32, n, info). ValueError says why a
    picture should be thrown away. info["scale"] and info["shift"]: page fraction = picture pixel * scale + shift."""
    full = max(np.shape(gray)[:2])
    ink = read_ink(gray)
    raw, s, shift = place(ink, size_mm)
    s, shift = s * max(ink.shape) / full, shift
    mask = silhouette(raw)
    hull = cv2.contourArea(cv2.convexHull(cv2.findNonZero(raw)))
    if raw.sum() > 0.4 * hull or cv2.morphologyEx(raw, cv2.MORPH_OPEN, disc(2.5)).sum() > 0.15 * hull:
        raise ValueError("mostly filled")
    check_single(mask)
    bones = skeletonize(raw > 0)
    dist = cv2.distanceTransform(raw, cv2.DIST_L2, 5) / PX
    thin = 2 * float(np.median(dist[bones]))
    dots, solid = one_line(raw, thin)
    skel = skeletonize(solid > 0).astype(np.uint8)
    dist = cv2.distanceTransform(solid, cv2.DIST_L2, 5) / PX
    width = 2 * float(np.median(dist[skel > 0]))    # larger than thin where lines are drawn as two edges
    eyes, patches, taken = find_blobs(dots, raw, width, skel)
    eyes = spread(eyes)
    apart = eyes_apart(eyes, raw)
    loops = [oval(e) for e in eyes]
    for p in loops:
        cv2.fillPoly(taken, [np.round(p * PX).astype(np.int32)], 1)
        cv2.polylines(taken, [np.round(p * PX).astype(np.int32)], True, 1, int(2.4 * PX))  # no line may hug an eye
    skel[taken > 0] = 0
    paths = join(tidy(*graph(skel), width))
    paths = undouble(bridge(paths) + patches, size_mm)
    y, x = np.nonzero(bones)
    original = (np.stack([x, y], 1) + 0.5) / PX
    out, n, info = finish(paths, loops, eye_weights(eyes), mask, original, raw, size_mm, dear)
    grow, mid = info.pop("grow"), info.pop("mid")
    info.update(eyes_apart=apart, line_mm=round(thin, 2), scale=s * grow / size_mm, shift=((shift - mid) * grow / size_mm + 0.5).tolist())
    return out, n, info


def from_polylines(lines, size_mm=120):
    """Lines as lists of points, any units (Quick, Draw!) -> the same as trace()."""
    lines = [np.asarray(p, np.float64).reshape(-1, 2) for p in lines if len(p)]
    if not lines:
        raise ValueError("blank")
    every = np.vstack(lines)
    lo, hi = every.min(0), every.max(0)
    if (hi - lo).max() <= 0:
        raise ValueError("blank")
    s = FILL * size_mm / (hi - lo).max()
    mm = lambda p: (p - (lo + hi) / 2) * s + size_mm / 2
    ink = np.zeros((int(size_mm * PX),) * 2, np.uint8)
    paths, eyes, original = [], [], []
    others = [even(mm(p)) for p in lines]
    for p in others:
        cv2.polylines(ink, [np.round(p * PX).astype(np.int32)], False, 1, PX)
        original.append(p)
        box, L = np.ptp(p, axis=0), path_length(p)
        if box.max() < 5.5 and (L > 2 * box.max() or L < 2.5):  # a small ring, a scribble or a dot
            if L < 2.5 and any(np.linalg.norm(q - p[0], axis=1).min() < 2.5 for q in others if q is not p):
                continue                            # a slip of the finger beside a line
            eyes.append(dict(mid=(p.min(0) + p.max(0)) / 2, a=box.max(), b=box.min(), ang=0.0 if box[0] >= box[1] else math.pi / 2, solid=1.0))
        else:
            paths.append(p)
    mask = silhouette(ink)
    check_single(mask)
    eyes = spread(eyes)
    loops = [oval(e) for e in eyes]
    paths = undouble(bridge(paths), size_mm)
    out, n, info = finish(paths, loops, eye_weights(eyes), mask, np.vstack(original), ink, size_mm)
    info.pop("grow"), info.pop("mid")
    return out, n, info


# ---------------------------------------------------------------- sets
def save_set(out, rows, bad):
    """rows: (strokes, n, info, item). bad: (id, reason)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "strokes.npy", np.stack([r[0] for r in rows]) if rows else np.zeros((0, N, 4, 2), np.float32))
    np.save(out / "n.npy", np.array([r[1] for r in rows], np.uint8))
    with open(out / "items.jsonl", "w") as f:
        f.writelines(json.dumps(r[3], ensure_ascii=False) + "\n" for r in rows)
    keys = ("covered", "kept", "price", "stray", "strokes", "length_mm", "eyes")
    with open(out / "measured.jsonl", "w") as f:    # in the order of items.jsonl, to be stricter later without tracing again
        f.writelines(json.dumps({k: r[2][k] for k in keys}) + "\n" for r in rows)
    mean = lambda k: round(float(np.mean([r[2][k] for r in rows])), 4) if rows else None
    log = dict(kept=len(rows), rejected=len(bad), reasons=dict(collections.Counter(r for _, r in bad).most_common()),
               mean={k: mean(k) for k in keys}, rejected_items=bad)
    (out / "trace.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({k: v for k, v in log.items() if k != "rejected_items"}))


def one_thread():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def _picture(job):
    folder, item = job
    try:
        img = cv2.imread(str(Path(folder) / item["file"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("unreadable file")
        if item.get("rank", 1) > MAX_RANK:
            raise ValueError("looks like another animal")
        got = trace(img, dear=STRIPED.get(item["animal"], DEAR))
        if ANIMALS.get(item["animal"], ("", ""))[1] in FACES and got[2]["eyes_apart"] > TWO_HEADS:
            raise ValueError("a head at each end")
        return (*got, {"animal": item["animal"], "text": item["text"], "source": "flux", "id": item["id"]})
    except ValueError as e:
        return item["id"], str(e)
    except Exception as e:                          # one odd picture must not end a run of 36,000; it shows in the counts
        return item["id"], f"bug: {e!r}"[:80]


def pool(workers):
    # spawn: forking after OpenCV and torch have started threads can hang on Linux
    return mp.get_context("spawn").Pool(workers or os.cpu_count(), one_thread)


def prepare_pictures(folder, out, workers=None, ahead=False):
    """In lots of 1000, each kept beside the pictures, so that a second run only does what is missing. ahead: only the full lots
    that check.py has seen, and no set yet; for the time in which make.py is still drawing."""
    items = [json.loads(x) for x in open(Path(folder) / "items.jsonl") if x.strip()]
    seen = Path(folder) / "check.jsonl"             # check.py's opinion of which animal it is, if it has run
    rank = {c["id"]: c["rank"] for c in map(json.loads, open(seen))} if seen.exists() else {}
    lots = [items[k:k + 1000] for k in range(0, len(items), 1000)]
    if ahead:
        lots = [lot for lot in lots if len(lot) == 1000 and all(i["id"] in rank for i in lot)]
    code = hashlib.md5(Path(__file__).read_bytes()).hexdigest()[:6]     # another tracer, other results
    got, todo = [], []
    for lot in lots:
        jobs = [(str(folder), dict(i, rank=rank.get(i["id"], 1))) for i in lot]
        todo.append((Path(folder) / f"traced_{code}_{hashlib.md5(json.dumps(jobs).encode()).hexdigest()[:10]}.pkl", jobs))
    with pool(workers) as p:
        for file, jobs in todo:
            if not file.exists():
                file.with_suffix(".part").write_bytes(pickle.dumps(list(p.imap(_picture, jobs, 16))))
                file.with_suffix(".part").rename(file)
            got += pickle.loads(file.read_bytes())
    if ahead:
        print(f"{len(todo)} lots done, {sum(len(g) == 4 for g in got)} of {len(got)} pictures usable")
        return
    save_set(out, [g for g in got if len(g) == 4], [g for g in got if len(g) == 2])


def fetch(url, start=None, size=None, tries=4):
    head = {} if start is None else {"Range": f"bytes={start}-{start + size - 1}"}
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=60) as r:
                data, whole = r.read(), int(r.headers.get("Content-Length", -1))
            if whole >= 0 and len(data) != whole:   # would look like the end of the file
                raise OSError("cut short")
            return data
        except urllib.error.HTTPError as e:
            if e.code == 416:                       # past the end of the file
                return b""
            if k == tries - 1:
                raise
        except (OSError, http.client.HTTPException):
            if k == tries - 1:
                raise
        time.sleep(2 ** k)


def doodles(name, chunk=1 << 20):
    """Recognised doodles of one Quick, Draw! category, reading the file piece by piece."""
    url, at, rest = QUICKDRAW + urllib.parse.quote(name) + ".ndjson", 0, b""
    while True:
        data = fetch(url, at, chunk)
        at += len(data)
        lines = (rest + data).split(b"\n")
        rest = lines.pop()
        for line in lines:
            d = json.loads(line)
            if d["recognized"]:
                yield d["key_id"], [np.array(s, np.float64).T for s in d["drawing"]]
        if len(data) < chunk:
            return


def _animal(job):
    name, theirs, want = job
    good, bad = [], []
    for key, lines in doodles(theirs):
        try:
            good.append((*from_polylines(lines), {"animal": name, "text": article(name), "source": "quickdraw", "id": key}))
        except ValueError as e:
            bad.append((key, str(e)))
        if len(good) >= want:
            break
    return good, bad


def quickdraw_names():
    have = set(fetch(CATEGORIES).decode().split("\n"))
    return {a: RENAMED.get(a, a) for a in ANIMALS if a not in UNSEEN and RENAMED.get(a, a) in have}


def prepare_quickdraw(out, per_animal=1000, workers=None):
    names = quickdraw_names()
    print(len(names), "animals:", ", ".join(names))
    with pool(workers) as p:
        got = p.map(_animal, [(a, b, per_animal) for a, b in names.items()], 1)
    save_set(out, [r for g, _ in got for r in g], [r for _, b in got for r in b])


# ---------------------------------------------------------------- looking at it
def cell(strokes, n, info=None, picture=None, side=360):
    """picture | strokes | strokes over picture, each stroke in its own colour from first (blue) to last (red)."""
    page = cv2.cvtColor(D.draw(strokes[:n], side) if n else np.full((side, side), 255, np.uint8), cv2.COLOR_GRAY2BGR)
    if picture is None:
        return page
    A = np.array([[info["scale"], 0, info["shift"][0]], [0, info["scale"], info["shift"][1]]]) * side if n else np.array([[side / max(picture.shape), 0, 0], [0, side / max(picture.shape), 0]])
    pic = cv2.warpAffine(cv2.GaussianBlur(picture, (0, 0), 0.8), A, (side, side), flags=cv2.INTER_AREA, borderValue=255)
    pic = cv2.cvtColor(pic, cv2.COLOR_GRAY2BGR)
    over = 255 - (255 - pic) // 3
    for i, p in enumerate(D.curve(strokes[:n])):
        col = cv2.applyColorMap(np.uint8([[40 + 200 * i // max(n - 1, 1)]]), cv2.COLORMAP_JET)[0, 0].tolist()
        cv2.polylines(over, [np.round(p * side * 16).astype(np.int32)], False, col, 2, cv2.LINE_AA, 4)
        cv2.circle(over, tuple(int(v) for v in p[0] * side), 3, col, -1, cv2.LINE_AA)
    return np.concatenate([pic, page, over], 1)


def sheet(src, out, n=12, seed=0, columns=2, side=360):
    src, cells = Path(src), []
    rng = np.random.default_rng(seed)
    if (src / "strokes.npy").exists():
        c, k = np.load(src / "strokes.npy"), np.load(src / "n.npy")
        text = [json.loads(x)["text"] for x in open(src / "items.jsonl")]
        for i in np.sort(rng.choice(len(c), min(n, len(c)), replace=False)):
            cells.append((cell(c[i], int(k[i]), side=side), f"{text[i]}, {k[i]}"))
    else:
        files = sorted(f for f in src.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
        for i in np.sort(rng.choice(len(files), min(n, len(files)), replace=False)):
            g = cv2.imread(str(files[i]), cv2.IMREAD_GRAYSCALE)
            try:
                s, k, info = trace(g)
                note = f"{files[i].stem[:24]}  n {k}  covered {info['covered']:.2f}  kept {info['kept']:.2f}  price {info['price']:.0f}  stray {info['stray']:.2f}"
            except ValueError as e:
                s, k, info, note = np.zeros((N, 4, 2), np.float32), 0, None, f"{files[i].stem[:24]}  REJECTED: {e}"
            cells.append((cell(s, k, info, g, side), note))
    done = []
    for img, note in cells:
        cv2.putText(img, note, (6, 14), 0, 0.42, (0, 90, 200), 1, cv2.LINE_AA)
        done.append(cv2.copyMakeBorder(img, 0, 4, 0, 6, cv2.BORDER_CONSTANT, value=(190, 190, 190)))
    while len(done) % columns:
        done.append(np.full_like(done[0], 255))
    cv2.imwrite(str(out), np.concatenate([np.concatenate(done[i:i + columns], 1) for i in range(0, len(done), columns)]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["pictures", "quickdraw", "sheet"])
    ap.add_argument("src", nargs="?")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-animal", type=int, default=1000)
    ap.add_argument("--workers", type=int, help="default: all cores")
    ap.add_argument("--ahead", action="store_true", help="pictures: trace the full lots so far, while more are being drawn")
    ap.add_argument("--n", type=int, default=12, help="drawings on the sheet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--columns", type=int, default=2)
    a = ap.parse_args()
    if a.what != "quickdraw" and not a.src:
        ap.error("which folder?")
    if a.what == "pictures":
        prepare_pictures(a.src, a.out, a.workers, a.ahead)
    elif a.what == "quickdraw":
        prepare_quickdraw(a.out, a.per_animal, a.workers)
    else:
        one_thread()
        sheet(a.src, a.out, a.n, a.seed, a.columns)
