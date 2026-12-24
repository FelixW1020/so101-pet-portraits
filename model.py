"""Canvas JEPA: page + commanded stroke + arm vector -> embedding of the page afterwards.

Follows LeWorldModel (arXiv 2603.19312): an encoder and a predictor trained together from pixels
with a next-embedding loss plus SIGReg, which keeps embeddings from collapsing. Differences:
a 14 x 14 grid of patch embeddings instead of one vector (pen lines are fine detail), the predictor
outputs a change to the page embedding, and it is told which arm is drawing (`z`, see sim.py).
The "local" encoder sees 16 px around each patch and is not told where the patch is, so SIGReg over
inked patches can only be satisfied by describing the ink. The first version ("vit") lost position.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from sim import ARM_DIM, bezier, ideal

GRID = 14


class SIGReg(nn.Module):
    """Pushes a batch of embeddings towards N(0, I) along random directions. From LeWorldModel (MIT)."""

    def __init__(self, knots=17, num_proj=512):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots)
        dt = 3 / (knots - 1)
        w = torch.full((knots,), 2 * dt)
        w[[0, -1]] = dt
        phi = torch.exp(-t.square() / 2)
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", w * phi)

    def forward(self, x):
        """x: (groups, batch, dim); each group is tested on its own."""
        A = torch.randn(x.size(-1), self.num_proj, device=x.device)
        A = A / A.norm(dim=0)
        xt = (x @ A).unsqueeze(-1) * self.t
        err = (xt.cos().mean(-3) - self.phi).square() + xt.sin().mean(-3).square()
        return ((err @ self.weights) * x.size(-2)).mean()


class Block(nn.Module):
    def __init__(self, dim, heads, cond=False):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(dim, elementwise_affine=not cond)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=not cond)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim)) if cond else None
        if cond:
            nn.init.zeros_(self.ada[1].weight)
            nn.init.zeros_(self.ada[1].bias)

    def attn(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        return self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))

    def forward(self, x, c=None):
        if self.ada is None:
            x = x + self.attn(self.n1(x))
            return x + self.mlp(self.n2(x))
        s1, k1, g1, s2, k2, g2 = self.ada(c)[:, None].chunk(6, -1)
        x = x + (1 + g1) * self.attn(self.n1(x) * (1 + k1) + s1)
        return x + (1 + g2) * self.mlp(self.n2(x) * (1 + k2) + s2)


def fourier(p, bands=8):
    """(..., 2) page positions -> sines and cosines, finest wavelength ~2 mm."""
    f = math.pi * 2.0 ** torch.arange(bands, device=p.device)
    a = p[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


class CanvasJEPA(nn.Module):
    def __init__(self, size=112, dim=192, latent=64, enc_depth=4, pred_dim=256, pred_depth=5, n_pts=16,
                 encoder="vit", picture=False):
        super().__init__()
        self.cfg = dict(size=size, dim=dim, latent=latent, enc_depth=enc_depth, pred_dim=pred_dim,
                        pred_depth=pred_depth, n_pts=n_pts, encoder=encoder, picture=picture)
        patch = size // GRID
        self.n_pts = n_pts
        self.local = encoder == "local"
        g = (torch.arange(GRID) + 0.5) / GRID
        self.register_buffer("centres", torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).view(-1, 2))
        if self.local:
            mid = [m for _ in range(enc_depth) for m in (nn.Conv2d(dim, dim, 1), nn.GELU())]
            self.loc = nn.Sequential(nn.Conv2d(1, dim, 2 * patch, patch, patch // 2), nn.GELU(), *mid,
                                     nn.Conv2d(dim, latent, 1))
        else:
            self.patch = nn.Conv2d(1, dim, patch, patch)
            self.pos = nn.Linear(32, dim)
            self.enc = nn.ModuleList([Block(dim, 3) for _ in range(enc_depth)])
            self.proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, latent))
        self.p_in = nn.Linear(latent, pred_dim)
        self.p_pos = nn.Linear(32, pred_dim)
        # optional: also show the predictor the stroke as commanded, drawn as a picture
        self.p_pic = nn.Conv2d(1, pred_dim, 3 * patch, patch, patch) if picture else None
        self.s_in = nn.Sequential(nn.Linear(32 + 1 + 2, pred_dim), nn.GELU(), nn.Linear(pred_dim, pred_dim))
        self.z_in = nn.Sequential(nn.Linear(ARM_DIM, pred_dim), nn.GELU(), nn.Linear(pred_dim, pred_dim))
        self.pred = nn.ModuleList([Block(pred_dim, 4, cond=True) for _ in range(pred_depth)])
        self.p_out = nn.Sequential(nn.LayerNorm(pred_dim), nn.Linear(pred_dim, latent))

    def encode(self, page):
        """(B, H, W) photo, 1 = white -> (B, 196, latent)."""
        if self.local:
            return self.loc((1 - page)[:, None]).flatten(2).transpose(1, 2)
        x = self.patch((1 - page)[:, None]).flatten(2).transpose(1, 2) + self.pos(fourier(self.centres))
        for b in self.enc:
            x = b(x)
        return self.proj(x)

    def predict(self, emb, ctrl, z):
        pts = bezier(ctrl, self.n_pts)
        d = torch.cat([pts[:, 1:] - pts[:, :-1], pts[:, -1:] - pts[:, -2:-1]], 1) * 10
        t = torch.linspace(-1, 1, self.n_pts, device=pts.device)[None, :, None].expand(len(pts), -1, 1)
        s = self.s_in(torch.cat([fourier(pts), t, d], -1))
        x = self.p_in(emb) + self.p_pos(fourier(self.centres))
        if self.p_pic is not None:
            x = x + self.p_pic(ideal(ctrl, self.cfg["size"])[:, None]).flatten(2).transpose(1, 2)
        x = torch.cat([x, s], 1)
        c = self.z_in(z)
        for b in self.pred:
            x = b(x, c)
        return emb + self.p_out(x[:, :emb.size(1)])


class Probe(nn.Module):
    """Reads ink back out of an embedding. Trained on detached embeddings: it measures the JEPA
    and never teaches it."""

    def __init__(self, size=112, latent=64, dim=192):
        super().__init__()
        self.patch = size // GRID
        self.net = nn.Sequential(nn.Linear(latent, dim), nn.GELU(), nn.Linear(dim, 2 * dim), nn.GELU(),
                                 nn.Linear(2 * dim, self.patch ** 2))

    def forward(self, emb):
        x = self.net(emb).view(-1, GRID, GRID, self.patch, self.patch)
        return x.permute(0, 1, 3, 2, 4).reshape(-1, GRID * self.patch, GRID * self.patch)
