"""A description -> at most 32 strokes: a frozen text encoder and the flow-matching transformer of
../artist/model.py, which explains the method. Two things differ from the photo version:

- Words take the place of image patches. Descriptions differ in length, so padding is masked out.
- A drawing may need fewer than 32 strokes. Each slot has a ninth number, +1 if the slot is used and -1 if
  not, noised and predicted like the other eight. The place of an unused slot is not trained. The flow
  needs the mean over both cases, with unused slots at the page's centre (0 for the network), and that
  mean is (place if used) x (chance of being used). `sample` multiplies the two.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE.parent / "artist", HERE):  # this folder first: both have a train.py
    if str(p) in sys.path:
        sys.path.remove(str(p))
    sys.path.insert(0, str(p))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from data import MARGIN, N_STROKES, curve, direct  # noqa: E402  (../artist)
from model import SCALE, Block, half, to_ctrl, to_x  # noqa: E402  (../artist)

PAGE_MM = 120
MIN_LONG, MIN_ACROSS = 8 / PAGE_MM, 5 / PAGE_MM  # FORMAT.md: the arm cannot draw anything smaller
TOKENS = 40  # the longest request made from animals.py has 35


class Words(nn.Module):
    """Frozen FLAN-T5 (Apache-2.0), encoder only. Texts -> tokens (B, L, 768) and which of them are real (B, L).
    Always 32-bit: T5 overflows in float16, and the Mac must get the numbers the model was trained on."""

    def __init__(self, name="google/flan-t5-base"):
        super().__init__()
        from transformers import AutoTokenizer, T5EncoderModel, logging
        logging.set_verbosity_error()  # it would report that the decoder's weights are not used
        self.name, self.tok = name, AutoTokenizer.from_pretrained(name)
        self.net = T5EncoderModel.from_pretrained(name, use_safetensors=True, dtype=torch.float32).eval().requires_grad_(False)
        self.dim = self.net.config.d_model

    @torch.no_grad()
    def forward(self, texts, pad="longest"):
        t = self.tok(list(texts), padding=pad, max_length=TOKENS, truncation=True, return_tensors="pt").to(self.net.device)
        h = self.net(input_ids=t.input_ids, attention_mask=t.attention_mask).last_hidden_state
        real = t.attention_mask.bool()
        return F.layer_norm(h, h.shape[-1:]) * real[..., None], real


class TextBlock(Block):
    """The artist's block, except that strokes cannot look at padding."""

    def attend(self, q, k, v, mask=None):
        f = lambda z: z.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        return F.scaled_dot_product_attention(f(q), f(k), f(v), attn_mask=mask).transpose(1, 2).flatten(2)

    def forward(self, x, mem, real, c):
        s1, k1, g1, s2, k2, g2, s3, k3, g3 = (c + self.shift[None]).unsqueeze(2).unbind(1)
        d = lambda z: F.dropout(z, self.drop, self.training)
        x = x + g1 * d(self.o1(self.attend(*self.qkv(self.n1(x) * (1 + k1) + s1).chunk(3, -1))))
        x = x + g2 * d(self.o2(self.attend(self.q(self.n2(x) * (1 + k2) + s2), *self.kv(mem).chunk(2, -1), real[:, None, None])))
        return x + g3 * d(self.mlp(self.n3(x) * (1 + k3) + s3))


class TextArtist(nn.Module):
    def __init__(self, feat_dim=768, dim=384, depth=8, heads=6, drop=0.1):
        super().__init__()
        self.cfg = dict(feat_dim=feat_dim, dim=dim, depth=depth, heads=heads, drop=drop)
        self.inp, self.slot = nn.Linear(9, dim), nn.Parameter(0.02 * torch.randn(N_STROKES, dim))
        self.mem = nn.Sequential(nn.Linear(feat_dim, dim), nn.GELU(), nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.none = nn.Parameter(0.02 * torch.randn(dim))  # stands in for the words when they are hidden
        self.time = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.whole = nn.Linear(dim, dim)  # the mean of the words joins the time signal, so every block hears it
        self.cond = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))
        self.blocks = nn.ModuleList(TextBlock(dim, heads, drop) for _ in range(depth))
        self.norm, self.out = nn.LayerNorm(dim), nn.Linear(dim, 9)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.normal_(self.cond[-1].weight, std=1e-3)
        with torch.no_grad():
            self.cond[-1].bias.view(9, dim)[[2, 5, 8]] = 0.3  # start with every branch partly open

    def forward(self, x, t, feats, hide=None):
        """Half-noised slots (B, 32, 9), t (B,) in 0-1, (tokens, which are real) -> finished slots (B, 32, 9)."""
        words, real = feats
        f = torch.exp(-math.log(1e4) * torch.arange(128, device=x.device) / 128) * t[:, None] * 1000
        with half(x):
            mem = self.mem(words)
            if hide is not None:  # one stand-in token, so the length of the text is hidden too
                first = torch.arange(real.shape[1], device=x.device) == 0
                mem = torch.where(hide[:, None, None], self.none.to(mem.dtype), mem)
                real = torch.where(hide[:, None], first, real)
            mean = (mem * real[..., None]).sum(1) / real.sum(1, keepdim=True)
            c = self.cond(self.time(torch.cat([f.sin(), f.cos()], -1)) + self.whole(mean)).unflatten(-1, (9, -1))
            x = self.inp(x) + self.slot
            for b in self.blocks:
                x = b(x, mem, real, c)
            x = self.out(self.norm(x))
        return x.float()


def slots(n):
    """How many strokes each drawing has (B,) -> which slots are used (B, 32)."""
    return torch.arange(N_STROKES, device=n.device) < n[:, None]


def flow_loss(model, feats, ctrl, n, hide=0.1, gen=None, joint=0.0):
    """As in ../artist/model.py: t = 0 is noise, t = 1 the drawing, and the weight 1 / (1 - t)^2, capped at 25,
    turns the error in the finished drawing into the error in the flow's velocity."""
    B, dev, used = len(ctrl), ctrl.device, slots(n)
    ctrl = torch.where(used[..., None, None], ctrl, 0.5)  # whatever an unused slot holds, it counts as the page's centre
    x1 = torch.cat([to_x(ctrl), 2.0 * used[..., None] - 1], -1)
    rand, randn = (lambda *s, f=f: f(*s, device=dev, generator=gen) for f in (torch.rand, torch.randn))
    # mostly middling times, where the drawing is decided; 20% uniform, so the last sampling steps are met too
    t = torch.where(rand(B) < 0.2, rand(B), torch.sigmoid(randn(B) - 0.3))
    tt = t[:, None, None]
    mask = rand(B) < hide if hide else None
    pred = model((1 - tt) * randn(*x1.shape) + tt * x1, t, feats, mask)
    place = (pred[..., :8] - x1[..., :8]).square().mean(-1)
    line = SCALE ** 2 * (curve(to_ctrl(pred[..., :8])) - curve(ctrl)).square().mean((2, 3))
    err = ((place + line) * used).sum(1) / used.sum(1).clamp_min(1)    # each drawing counts the same, however few its strokes
    err = err + 0.25 * (pred[..., 8] - x1[..., 8]).square().mean(1)    # one number against sixteen: enough to be learned, not to lead
    if joint:   # ends of different strokes that lie within 2 mm of each other: their places relative to each other
        ends = lambda c: c[:, :, [0, 3]].flatten(1, 2)
        own, live = torch.arange(2 * N_STROKES, device=dev) // 2, used.repeat_interleave(2, 1)
        a, b = ends(ctrl), ends(to_ctrl(pred[..., :8]))
        gap = a[:, :, None] - a[:, None]
        meet = (gap.square().sum(-1) < (2 / PAGE_MM) ** 2) & (own[:, None] != own) & live[:, :, None] & live[:, None]
        off = (b[:, :, None] - b[:, None] - gap).square().mean(-1)
        err = err + joint * SCALE ** 2 * (off * meet).sum((1, 2)) / meet.sum((1, 2)).clamp_min(1)
    return (err / (1 - t).clamp_min(0.2).square()).mean()


# ---------------------------------------------------------------- limits
def size(ctrl):
    """Length of each stroke, and its extent along the longer side, in page fractions."""
    p = curve(ctrl)
    return p.diff(dim=-2).norm(dim=-1).sum(-1), (p.amax(-2) - p.amin(-2)).amax(-1)


def legal(ctrl):
    """Any strokes (..., 4, 2) -> strokes the arm can draw, and how much each had to grow (at most by a third).
    A small one grows about its middle to the smallest size; ink outside the margin moves back in, by as much as it was out."""
    long, across = size(ctrl)
    grow = torch.maximum(MIN_LONG / long.clamp_min(1e-6), MIN_ACROSS / across.clamp_min(1e-6))
    mid = curve(ctrl).mean(-2, keepdim=True)
    ctrl = mid + (ctrl - mid) * (grow * 1.001).clamp(1, 4 / 3)[..., None, None]
    p = curve(ctrl)
    # a bend's outermost point can lie between two of the 40 points, by at most this much
    miss = 6 / 8 / 39 ** 2 * (ctrl[..., 2:, :] - 2 * ctrl[..., 1:-1, :] + ctrl[..., :-2, :]).abs().amax(-2, keepdim=True)
    lo, hi = p.amin(-2, keepdim=True) - miss, p.amax(-2, keepdim=True) + miss
    s = ((1 - 2 * MARGIN) / (hi - lo).clamp_min(1e-6)).clamp(max=1)
    lo, hi, ctrl = lo * s, hi * s, ctrl * s
    return ctrl + (MARGIN - lo).clamp_min(0) - (hi - 1 + MARGIN).clamp_min(0), grow


def tidy(ctrl, used):
    """Strokes as FORMAT.md wants them -> (B, 32, 4, 2) with the used ones first and in order, and how many.

    A stroke less than a quarter under the smallest size is enlarged, not dropped: eyes are traced at that very
    size, and dropping every eye that comes out 0.1 mm small would leave faces blank."""
    ctrl, grow = legal(ctrl)
    used = used & (grow <= 4 / 3)
    order = (torch.arange(N_STROKES, device=ctrl.device) + N_STROKES * ~used).argsort(1)
    n = used.sum(1)
    return torch.where(slots(n)[..., None, None], direct(ctrl).gather(1, order[..., None, None].expand_as(ctrl)), 0.0), n


@torch.no_grad()
def sample(model, feats, steps=50, guidance=1.0, gen=None):
    """(tokens, which are real) -> strokes (B, 32, 4, 2) in page fractions and how many are used (B,).
    guidance > 1 follows the words harder, at the price of variety and of strokes pushed past their place."""
    B, dev = len(feats[0]), feats[0].device
    x = torch.randn(B, N_STROKES, 9, device=dev, generator=gen)
    both = [torch.cat([f, f]) for f in feats]
    hide = torch.arange(2 * B, device=dev) >= B
    for i in range(steps):
        t = torch.full((B,), i / steps, device=dev)
        if guidance == 1:
            p = model(x, t, feats)
        else:
            a, b = model(x.repeat(2, 1, 1), t.repeat(2), both, hide).chunk(2)
            p = b + guidance * (a - b)
        if i == steps - 1:  # the slots are decided by now, so no weighing by chance
            return tidy(to_ctrl(p[..., :8]), p[..., 8] > 0)
        x1 = torch.cat([p[..., :8] * ((p[..., 8:] + 1) / 2).clamp(0, 1), p[..., 8:]], -1)
        x = x + (x1 - x) / (steps - i)


FINE = 0.35  # join() closes no gap longer than this share of the shorter stroke


def join(ctrl, n, reach=5.0):
    """Closes small gaps in finished drawings (B, 32, 4, 2): line ends within `reach` mm of each other move to their common middle, and
    an end that finds no other end but a line within 0.7 reach moves onto it. The control point next to an end moves along,
    so the line keeps its direction there."""
    out, r = ctrl.clone().cpu(), reach / PAGE_MM
    for c, k in zip(out, n.tolist()):
        if k < 1:
            continue
        c = c[:k]
        e, length = c[:, [0, 3]].flatten(0, 1), size(c)[0].repeat_interleave(2)      # e[2i], e[2i + 1]: the ends of stroke i
        own = torch.arange(2 * k) // 2
        d = torch.cdist(e, e)
        d[(own[:, None] == own) & (length[:, None] < 4 * r)] = 9.0                   # a short stroke must not close on itself,
        d.fill_diagonal_(9.0)
        d[d > FINE * torch.minimum(length[:, None], length)] = 9.0                   # small strokes, as in a face, only close small gaps
        group = list(range(2 * k))
        for f in d.flatten().argsort().tolist():
            i, j = divmod(f, 2 * k)
            if d[i, j] > r:
                break
            if group[i] != group[j]:
                both = [m for m in range(2 * k) if group[m] in (group[i], group[j])]
                short = [int(own[m]) for m in both if length[m] < 4 * r]                 # nor through others, as the halves of an eye would
                if len(short) == len(set(short)) and torch.cdist(e[both], e[both]).max() <= 1.3 * r:
                    g = group[i]
                    for m in both:
                        group[m] = g
        new = e.clone()
        for g in set(group):
            m = [i for i in range(2 * k) if group[i] == g]
            if len(m) > 1:
                new[m] = e[m].mean(0)
            else:
                line = curve(c).clone()
                line[own[m[0]]] = 9.0
                gap = (line.flatten(0, 1) - e[m[0]]).norm(dim=-1)
                if gap.min() < min(0.7 * r, FINE * length[m[0]]):
                    new[m[0]] = line.flatten(0, 1)[gap.argmin()]
        move = (new - e).view(k, 2, 2)
        c[:, 0] += move[:, 0]; c[:, 1] += move[:, 0]; c[:, 2] += move[:, 1]; c[:, 3] += move[:, 1]
    out = out.to(ctrl.device)
    return tidy(out, slots(n))


def loose(ctrl, n, reach=2.0):
    """Share of a drawing's line ends that touch no other line within `reach` mm (B,): whiskers and tails have some, scribbles many."""
    p, used = curve(ctrl)[:, :, ::2], slots(n)                                       # (B, 32, 20, 2)
    e = ctrl[:, :, [0, 3]].flatten(1, 2)
    d = torch.cdist(e, p.flatten(1, 2)).unflatten(-1, p.shape[1:3])                   # end -> every point of every stroke
    own = torch.arange(N_STROKES, device=ctrl.device).repeat_interleave(2)[:, None] == torch.arange(N_STROKES, device=ctrl.device)
    d = d.masked_fill(own[None, :, :, None] | ~used[:, None, :, None], 9.0).amin((2, 3))
    # a stroke that closes on itself has no loose end either
    d = torch.minimum(d, (ctrl[:, :, 0] - ctrl[:, :, 3]).norm(dim=-1).repeat_interleave(2, 1))
    live = used.repeat_interleave(2, 1)
    return ((d > reach / PAGE_MM) & live).sum(1) / live.sum(1).clamp_min(1)


def line_distance(a, na, b, nb):
    """How far apart two drawings are, in mm: mean distance from ink in one to the nearest ink in the other,
    both ways. (B,). An empty page is a page's width away from everything."""
    p, q = curve(a)[:, :, ::3].flatten(1, 2), curve(b)[:, :, ::3].flatten(1, 2)
    k = p.shape[1] // N_STROKES
    u, v = slots(na).repeat_interleave(k, 1), slots(nb).repeat_interleave(k, 1)
    d = torch.cdist(p, q).masked_fill(~(u[:, :, None] & v[:, None]), 1.0)
    one = lambda m, w: (m * w).sum(1) / w.sum(1).clamp_min(1)
    return torch.where((na > 0) & (nb > 0), PAGE_MM / 2 * (one(d.amin(2), u) + one(d.amin(1), v)), float(PAGE_MM))


def load(path, device):
    """A checkpoint of train.py -> the model, ready to draw, and the name of its text encoder."""
    k = torch.load(path, map_location="cpu", weights_only=True)
    model = TextArtist(**k["cfg"])
    model.load_state_dict(k["ema"])
    return model.to(device).eval(), k["encoder"]
