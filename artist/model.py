"""Photo -> 32 strokes: a frozen DINOv2 encoder and a flow-matching transformer over stroke points.

One photo has many good sketches. A model trained to output "the" sketch with a squared error
outputs their average, which is a tangle. Flow matching starts from random points and moves them to
one plausible sketch, so different noise gives different, separately sharp drawings.

The network predicts the finished strokes from half-noised ones, which allows a loss on the curve
itself: two sets of control points can trace nearly the same line. Curve points are a linear function
of control points, so with squared errors the best prediction is still the mean the flow needs.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from data import N_STROKES, curve, direct

SCALE = 4.0  # (page fraction - 0.5) * SCALE has a spread near 1, like the noise; SwiftSketch uses the same


def to_x(ctrl):
    return ((ctrl - 0.5) * SCALE).flatten(-2)


def to_ctrl(x):
    return x.unflatten(-1, (4, 2)) / SCALE + 0.5


def half(x):
    """16-bit floats inside the networks on CUDA only. Stroke geometry stays in 32-bit: bfloat16 rounds
    page positions to about 0.2 mm."""
    return torch.autocast(x.device.type, torch.bfloat16, enabled=x.device.type == "cuda")


class Encoder(nn.Module):
    """Frozen DINOv2 (Apache-2.0). A middle layer says where edges are, the last one what they belong to."""

    def __init__(self, name="facebook/dinov2-small"):
        super().__init__()
        from transformers import AutoModel
        self.net = AutoModel.from_pretrained(name, use_safetensors=True).eval().requires_grad_(False)
        n = self.net.config.num_hidden_layers
        self.layers, self.dim = (n // 2, n), 2 * self.net.config.hidden_size
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, img):
        """(B, 3, 224, 224) in 0-1 -> (B, 256, dim)."""
        with half(img):
            h = self.net(pixel_values=(img - self.mean) / self.std, output_hidden_states=True).hidden_states
        return torch.cat([F.layer_norm(h[i][:, 1:].float(), h[i].shape[-1:]) for i in self.layers], -1)


class Block(nn.Module):
    def __init__(self, dim, heads, drop):
        super().__init__()
        self.heads, self.drop = heads, drop
        self.n1, self.n2, self.n3 = (nn.LayerNorm(dim, elementwise_affine=False) for _ in range(3))
        self.qkv, self.q, self.kv = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim), nn.Linear(dim, 2 * dim)
        self.o1, self.o2 = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * dim, dim))
        self.shift = nn.Parameter(torch.zeros(9, dim))  # on top of the time signal all blocks share

    def attend(self, q, k, v):
        f = lambda z: z.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        return F.scaled_dot_product_attention(f(q), f(k), f(v)).transpose(1, 2).flatten(2)

    def forward(self, x, mem, c):
        s1, k1, g1, s2, k2, g2, s3, k3, g3 = (c + self.shift[None]).unsqueeze(2).unbind(1)
        d = lambda z: F.dropout(z, self.drop, self.training)
        x = x + g1 * d(self.o1(self.attend(*self.qkv(self.n1(x) * (1 + k1) + s1).chunk(3, -1))))
        x = x + g2 * d(self.o2(self.attend(self.q(self.n2(x) * (1 + k2) + s2), *self.kv(mem).chunk(2, -1))))
        return x + g3 * d(self.mlp(self.n3(x) * (1 + k3) + s3))


class Artist(nn.Module):
    def __init__(self, feat_dim, dim=384, depth=8, heads=6, patches=256, drop=0.1):
        super().__init__()
        self.cfg = dict(feat_dim=feat_dim, dim=dim, depth=depth, heads=heads, patches=patches, drop=drop)
        self.inp, self.slot = nn.Linear(8, dim), nn.Parameter(0.02 * torch.randn(N_STROKES, dim))
        self.mem = nn.Sequential(nn.Linear(feat_dim, dim), nn.GELU(), nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.where = nn.Parameter(0.02 * torch.randn(patches, dim))
        self.none = nn.Parameter(0.02 * torch.randn(dim))  # stands in for the photo when it is hidden
        self.time = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 9 * dim))
        self.blocks = nn.ModuleList(Block(dim, heads, drop) for _ in range(depth))
        self.norm, self.out = nn.LayerNorm(dim), nn.Linear(dim, 8)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.normal_(self.time[-1].weight, std=1e-3)
        with torch.no_grad():
            self.time[-1].bias.view(9, dim)[[2, 5, 8]] = 0.3  # start with every branch partly open

    def forward(self, x, t, feats, hide=None):
        """Half-noised strokes (B, 32, 8), t (B,) in 0-1, photo features -> finished strokes (B, 32, 8)."""
        f = torch.exp(-math.log(1e4) * torch.arange(128, device=x.device) / 128) * t[:, None] * 1000
        with half(x):
            mem = self.mem(feats) + self.where
            if hide is not None:
                mem = torch.where(hide[:, None, None], (self.none + self.where).to(mem.dtype), mem)
            c = self.time(torch.cat([f.sin(), f.cos()], -1)).unflatten(-1, (9, -1))
            x = self.inp(x) + self.slot
            for b in self.blocks:
                x = b(x, mem, c)
            x = self.out(self.norm(x))
        return x.float()


def flow_loss(model, feats, ctrl, hide=0.1, gen=None):
    """t = 0 is noise, t = 1 the sketch. Weight 1 / (1 - t)^2 turns the error in the finished sketch
    into the error in the flow's velocity; it is capped at 25 so nearly clean samples do not dominate."""
    x1, B = to_x(ctrl), len(ctrl)
    rn = lambda *s: torch.randn(*s, device=ctrl.device, generator=gen)
    # mostly middling times, where the drawing is decided; 20% uniform, or the last sampling steps
    # (t > 0.95) meet times the network has hardly seen
    t = torch.where(torch.rand(B, device=ctrl.device, generator=gen) < 0.2,
                    torch.rand(B, device=ctrl.device, generator=gen), torch.sigmoid(rn(B) - 0.3))
    tt = t[:, None, None]
    mask = torch.rand(B, device=ctrl.device, generator=gen) < hide if hide else None
    pred = model((1 - tt) * rn(*x1.shape) + tt * x1, t, feats, mask)
    err = (pred - x1).square().mean((1, 2))
    line = SCALE ** 2 * (curve(to_ctrl(pred)) - curve(ctrl)).square().mean((1, 2, 3))
    return ((err + line) / (1 - t).clamp_min(0.2).square()).mean()


@torch.no_grad()
def sample(model, feats, steps=50, guidance=1.0, gen=None, keep=False):
    """(B, 256, dim) -> strokes (B, 32, 4, 2) in page fractions. guidance > 1 follows the photo
    harder, but pushes strokes past their target: 2.0 took the smoke test from 0.4 to 0.9 mm off."""
    B, dev = len(feats), feats.device
    x = torch.randn(B, N_STROKES, 8, device=dev, generator=gen)
    path = []
    for i in range(steps):
        t = torch.full((B,), i / steps, device=dev)
        if guidance == 1:
            x1 = model(x, t, feats)
        else:
            hide = torch.arange(2 * B, device=dev) >= B
            a, b = model(x.repeat(2, 1, 1), t.repeat(2), feats.repeat(2, 1, 1), hide).chunk(2)
            x1 = b + guidance * (a - b)
        path.append(to_ctrl(x1))
        x = x + (x1 - x) / (steps - i)  # one Euler step; the last one lands on x1
    return (direct(to_ctrl(x)), path) if keep else direct(to_ctrl(x))


def line_distance(a, b):
    """How far apart two drawings are, in mm: mean distance from ink in one to the nearest ink in the
    other, both ways. (B, 32, 4, 2) each -> (B,)."""
    d = torch.cdist(curve(a).flatten(1, 2), curve(b).flatten(1, 2))
    return 60 * (d.amin(1).mean(1) + d.amin(2).mean(1))
