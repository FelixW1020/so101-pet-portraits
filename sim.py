"""Simulated marker on paper, drawn by an imperfect arm.

Units: page fractions (0-1) on a square page of PAGE_MM. A stroke is a cubic Bezier given by four
points (x, y), so 8 numbers. The arm is told a stroke (the command) and draws something slightly
different; `ArmParams` holds the 18 numbers that say how that arm goes wrong. Everything is batched
torch, so pages are made on the GPU while training and nothing is stored on disk.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

PAGE_MM = 120.0
N_PTS = 40          # points sampled along each stroke
MM = 1.0 / PAGE_MM  # one millimetre in page units

# name, size, mean, spread. Values are in the units used by `distort` below.
SPEC = [("offset", 2, 0.0, 1.5 * MM), ("rot", 1, 0.0, math.radians(1.0)), ("scale", 2, 0.0, 0.015),
        ("warp", 6, 0.0, 0.8 * MM), ("backlash", 2, 1.0 * MM, 0.5 * MM), ("lag", 1, 0.8 * MM, 0.4 * MM),
        ("width", 1, 1.0 * MM, 0.2 * MM), ("press", 3, 0.0, 1.0)]
ARM_DIM = sum(s[1] for s in SPEC)
# ARM_PLAY=wide: gear play as fitted from this arm's old recordings (docs/notes_arm.md), larger front
# to back (y) than sideways (x). Off by default so experiments already running do not change.
WIDE = os.environ.get("ARM_PLAY") == "wide"
PLAY = ((1.8 * MM, 3.0 * MM), (0.8 * MM, 1.5 * MM))
POSITIVE = {"backlash": 0.0, "lag": 0.05 * MM, "width": 0.5 * MM}


def sample_arms(n, device="cpu", gen=None):
    """n random arms as unit-normal vectors (n, 18): what the world model sees in simulation."""
    return torch.randn(n, ARM_DIM, device=device, generator=gen).clamp(-2.5, 2.5)


def unpack(z):
    out, i = {}, 0
    for name, k, mean, spread in SPEC:
        if name == "backlash" and WIDE:
            mean, spread = (z.new_tensor(p) for p in PLAY)
        v = mean + spread * z[:, i:i + k]
        out[name] = v.clamp_min(POSITIVE[name]) if name in POSITIVE else v
        i += k
    return out


def bezier(ctrl, n=N_PTS):
    """(B, 4, 2) control points -> (B, n, 2) points along the curve."""
    t = torch.linspace(0, 1, n, device=ctrl.device)[:, None]
    b = torch.stack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3], 0)  # 4,n,1
    return torch.einsum("bkd,knd->bnd", ctrl, b.expand(4, n, 2))


def smooth_error(pts, a):
    """The part of the error that depends only on where on the page the pen is."""
    c = pts - 0.5
    cos, sin = torch.cos(a["rot"]), torch.sin(a["rot"])
    x, y = c[..., 0], c[..., 1]
    r = torch.stack([cos * x - sin * y, sin * x + cos * y], -1) * (1 + a["scale"][:, None])
    u, v = 2 * x, 2 * y  # -1..1
    basis = torch.stack([u * u - 1 / 3, u * v, v * v - 1 / 3], -1)
    w = a["warp"].view(-1, 3, 2)
    return r + 0.5 + a["offset"][:, None] + torch.einsum("bnk,bkd->bnd", basis, w)


def distort(ctrl, z, noise=True, extra=None, gen=None):
    """Command -> (points really drawn, line width, ink 0-1) at N_PTS points.

    Order: position error, gear backlash (the pen trails the command inside a dead band), lag
    (corners are cut), then random wobble. The arm always arrives from the page's top-left, so the
    backlash starts on a known side. `extra(pts)` adds an error that is not in SPEC, used to test
    on an arm unlike any in training.
    """
    a = unpack(z)
    cmd = smooth_error(bezier(ctrl), a)
    if extra is not None:
        cmd = cmd + extra(cmd)
    half = a["backlash"] / 2
    p = cmd[:, 0] - half
    q, out = p, []
    step = (cmd[:, 1:] - cmd[:, :-1]).norm(dim=-1)
    for i in range(cmd.shape[1]):
        p = torch.maximum(torch.minimum(p, cmd[:, i] + half), cmd[:, i] - half)
        if i:
            q = q + (p - q) * (1 - torch.exp(-step[:, i - 1:i] / a["lag"]))
        out.append(q)
    pts = torch.stack(out, 1)
    B, n = pts.shape[:2]
    dev = pts.device
    c = 2 * (pts - 0.5)
    pr = 1.6 + 0.5 * a["press"][:, :1] + 0.7 * (a["press"][:, 1:2] * c[..., 0] + a["press"][:, 2:3] * c[..., 1])
    if noise:
        rnd = lambda *s: torch.randn(*s, device=dev, generator=gen)
        t = torch.linspace(0, 1, n, device=dev)[None, :, None]
        for k in (1, 2, 4):
            pts = pts + 0.12 * MM * rnd(B, 1, 2) * torch.sin(2 * math.pi * k * t + 6.28 * rnd(B, 1, 2))
        pts = pts + 0.2 * MM * rnd(B, 1, 2)
        pr = pr + 0.25 * rnd(B, 1)
    width = a["width"] * (0.65 + 0.7 * torch.sigmoid(pr - 1.2))
    ink = torch.sigmoid(5 * (pr + 0.2))
    return pts, width, ink


def render(pts, width, ink, size=224, chunk=13):
    """Ink coverage (B, size, size), 0 = bare paper, 1 = full ink."""
    B, n = pts.shape[:2]
    g = (torch.arange(size, device=pts.device) + 0.5) / size
    a, b = pts[:, :-1], pts[:, 1:]
    d = b - a
    width, ink = width[:, :-1], ink[:, :-1]  # one value per segment
    L2 = (d ** 2).sum(-1).clamp_min(1e-10)
    soft = 0.35 / size
    out = None
    for s in range(0, n - 1, chunk):
        ax, ay = a[:, s:s + chunk, 0], a[:, s:s + chunk, 1]
        dx, dy, l2 = d[:, s:s + chunk, 0], d[:, s:s + chunk, 1], L2[:, s:s + chunk]
        px = g[None, None] - ax[..., None]           # B,c,W
        py = g[None, None] - ay[..., None]           # B,c,H
        t = ((px * dx[..., None])[:, :, None] + (py * dy[..., None])[..., None]) / l2[..., None, None]
        t = t.clamp(0, 1)
        dist = torch.sqrt((px[:, :, None] - t * dx[..., None, None]) ** 2
                          + (py[..., None] - t * dy[..., None, None]) ** 2 + 1e-12)
        w = width[:, s:s + chunk, None, None] / 2
        cov = torch.sigmoid((w - dist) / soft) * ink[:, s:s + chunk, None, None]
        m = cov.amax(1)
        out = m if out is None else torch.maximum(out, m)
    return out


def ideal(ctrl, size=224, width_mm=1.0):
    """The stroke exactly as commanded."""
    pts = bezier(ctrl)
    one = torch.ones(pts.shape[:2], device=pts.device)
    return render(pts, width_mm * MM * one, one, size)


def random_strokes(n, device="cpu", gen=None):
    """Smooth random strokes, 6-60 mm long, kept inside a 6 mm margin."""
    r = lambda *s: torch.rand(*s, device=device, generator=gen)
    length = torch.exp(math.log(6 * MM) + r(n) * math.log(10))
    ang, bend1, bend2 = 6.2832 * r(n), 2.4 * (r(n) - 0.5), 2.4 * (r(n) - 0.5)
    start = 0.08 + 0.84 * r(n, 2)
    u = torch.stack([ang, ang + bend1, ang + bend1 + bend2], 1)
    steps = torch.stack([torch.cos(u), torch.sin(u)], -1) * (length / 3)[:, None, None]
    c = torch.cat([start[:, None], start[:, None] + steps.cumsum(1)], 1)
    lo, hi = c.amin(1, keepdim=True), c.amax(1, keepdim=True)
    c = c + (0.05 - lo).clamp_min(0) - (hi - 0.95).clamp_min(0)
    return c.clamp(0.02, 0.98)


def photo(ink, gen=None, grain=0.015):
    """Page of ink -> what the flattened camera picture looks like (uneven light, blur, noise)."""
    B, H, W = ink.shape
    dev = ink.device
    rnd = lambda *s: torch.randn(*s, device=dev, generator=gen)
    # flattening the photo is never perfect: shift by ~0.15 mm, and soften
    th = torch.zeros(B, 2, 3, device=dev)
    th[:, 0, 0] = th[:, 1, 1] = 1
    th[:, :, 2] = 2 * 0.15 * MM * rnd(B, 2)
    grid = F.affine_grid(th, (B, 1, H, W), align_corners=False)
    x = F.grid_sample(ink[:, None], grid, padding_mode="border", align_corners=False)
    g = torch.linspace(-1, 1, W, device=dev)
    light = 0.9 + 0.03 * rnd(B, 1, 1) + 0.04 * rnd(B, 1, 1) * g[None, None] + 0.04 * rnd(B, 1, 1) * g[None, :, None]
    dark = 0.85 + 0.05 * rnd(B, 1, 1)
    return (light * (1 - dark.clamp(0.6, 1) * x[:, 0]) + grain * rnd(B, H, W)).clamp(0, 1)


@torch.no_grad()
def sheets(n_sheets, n_strokes, size=224, device="cpu", z=None, strokes=None, extra=None, gen=None):
    """Draw n_sheets pages stroke by stroke. Returns z (S,18), cmd (S,T,4,2), ink pages (S,T+1,H,W)
    as uint8, where pages[:, t] is the page before stroke t."""
    z = sample_arms(n_sheets, device, gen) if z is None else z.expand(n_sheets, -1)
    cmd = random_strokes(n_sheets * n_strokes, device, gen).view(n_sheets, n_strokes, 4, 2) if strokes is None else strokes
    page = torch.zeros(n_sheets, size, size, device=device)
    pages = [(page * 255).to(torch.uint8)]
    for t in range(cmd.shape[1]):
        page = torch.maximum(page, render(*distort(cmd[:, t], z, extra=extra, gen=gen), size=size))
        pages.append((page * 255).to(torch.uint8))
    return z, cmd, torch.stack(pages, 1)


if __name__ == "__main__":
    import time
    import cv2
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    for size in (112, 224):
        sheets(4, 2, size, dev)
        t0 = time.time(); z, cmd, pages = sheets(32, 24, size, dev); pages.float().mean().item()
        print(f"{size}px: {32 * 24 / (time.time() - t0):.0f} strokes/s on {dev}")
    # how far the drawn line is from the command, over many arms
    z = sample_arms(4000); c = random_strokes(4000)
    e = (distort(c, z)[0] - bezier(c)).norm(dim=-1) * PAGE_MM
    print(f"error of a random arm: median {e.median():.2f} mm, 90% {e.quantile(0.9):.2f} mm")
    e0 = (distort(c, z)[0] - distort(c, z)[0]).norm(dim=-1) * PAGE_MM / 2 ** 0.5
    print(f"random part that cannot be learned: median {e0.median():.2f} mm")
    # contact sheet: top = commanded, bottom = photo of what the arm drew
    want = torch.stack([ideal(cmd[i], 224).amax(0) for i in range(4)])
    ph = photo(pages[:4, -1].float() / 255)
    img = torch.cat([torch.cat(list(1 - want.cpu()), 1), torch.cat(list(ph.cpu()), 1)], 0)
    cv2.imwrite("docs/img/01_simulator.png", cv2.resize((img.numpy() * 255).astype("uint8"), None, fx=2, fy=2, interpolation=cv2.INTER_AREA))
