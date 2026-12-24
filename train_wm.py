"""Train the canvas JEPA in simulation. Pages are made on the fly; nothing is stored.

    python train_wm.py --name mac_small --steps 4000                 # Mac
    python train_wm.py --name full --size 224 --batch 256 ...        # GPU
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sim
from model import CanvasJEPA, Probe, SIGReg

DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class RealStrokes:
    """Strokes from ControlSketch cat and dog sketches, turned, scaled, flipped and moved."""

    def __init__(self, held_out=False, path="data/controlsketch/prep_catdog/strokes.npy"):
        s = torch.tensor(np.load(path, allow_pickle=False), dtype=torch.float32)
        test = torch.arange(len(s)) % 4 == 0  # every 4th drawing: 50 cats and 50 dogs (the file is sorted)
        self.s = s[test if held_out else ~test].reshape(-1, 4, 2).to(DEV)

    def __call__(self, n, gen=None):
        r = lambda *k: torch.rand(*k, device=DEV, generator=gen)
        c = self.s[torch.randint(len(self.s), (n,), device=DEV, generator=gen)]
        mid = c.mean(1, keepdim=True)
        a, k, f = 6.2832 * r(n), 0.6 + 0.8 * r(n), (r(n) < 0.5) * 2.0 - 1
        R = torch.stack([torch.stack([a.cos() * f, -a.sin()], -1), torch.stack([a.sin() * f, a.cos()], -1)], 1)
        c = torch.einsum("bij,bnj->bni", R, c - mid) * k[:, None, None] + 0.1 + 0.8 * r(n, 1, 2)
        p = sim.bezier(c)
        c = c + (0.04 - p.amin(1, keepdim=True)).clamp_min(0) - (p.amax(1, keepdim=True) - 0.96).clamp_min(0)
        p = sim.bezier(c)
        ok = ((p > 0.02) & (p < 0.98)).all(-1).all(-1)
        return torch.where(ok[:, None, None], c, sim.random_strokes(n, DEV, gen))


class Pool:
    """A rolling set of simulated sheets; a few are replaced every step. Half the strokes are real."""

    def __init__(self, sheets, strokes, size):
        self.T, self.size = strokes, size
        self.real = RealStrokes()
        parts = [self.make(32) for _ in range(sheets // 32)]
        self.z, self.cmd, self.pages = (torch.cat(p) for p in zip(*parts))
        self.at = 0

    def make(self, n):
        k = n * self.T
        c = torch.where(torch.rand(k, 1, 1, device=DEV) < 0.5, self.real(k), sim.random_strokes(k, DEV))
        return sim.sheets(n, self.T, self.size, DEV, strokes=c.view(n, self.T, 4, 2))

    def refresh(self, n):
        z, cmd, pages = self.make(n)
        i = torch.arange(self.at, self.at + n, device=DEV) % len(self.z)
        self.z[i], self.cmd[i], self.pages[i] = z, cmd, pages
        self.at = (self.at + n) % len(self.z)

    def batch(self, n):
        s = torch.randint(len(self.z), (n,), device=DEV)
        t = torch.randint(self.T, (n,), device=DEV)
        return self.pages[s, t].float() / 255, self.pages[s, t + 1].float() / 255, self.cmd[s, t], self.z[s]


def line_error(new_ink, pts, ink):
    """mm between a predicted new line (ink map) and the line really drawn (points), both ways."""
    B, H, W = new_ink.shape
    g = (torch.arange(H, device=pts.device) + 0.5) / H
    px = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).view(1, -1, 2)
    m = new_ink.clamp_min(0).view(B, -1)
    m = m * (m > 0.3)
    d = torch.cdist(px.expand(B, -1, -1), pts) * sim.PAGE_MM
    a = (d.amin(2) * m).sum(1) / m.sum(1).clamp_min(1e-6)
    far = d.masked_fill((m == 0)[..., None], 20.0)
    b = (far.amin(1) * ink).sum(1) / ink.sum(1).clamp_min(1e-6)
    return (a + b) / 2, m.sum(1) > 0


@torch.no_grad()
def offset_error(model, pred, before, pts, w, ink, gen, reach=4.0, k=9):
    """mm by which a prediction is misplaced, read straight from the embeddings: shift the line
    really drawn around on a grid and see which shift looks most like the prediction. 0 = perfect."""
    B, size = len(pts), before.shape[-1]
    ax = torch.linspace(-reach, reach, k, device=DEV)
    cost = []
    for dy in ax:
        for dx in ax:
            d = torch.stack([dx, dy]) * sim.MM
            page = torch.maximum(before, sim.render(pts + d, w, ink, size))
            cost.append((model.encode(0.9 * (1 - 0.85 * page)) - pred).square().mean((1, 2)))
    c = torch.stack(cost, 1).view(B, k, k)
    i = c.flatten(1).argmin(1)
    iy, ix = i // k, i % k

    def refine(line, j):  # parabola through the best grid point and its neighbours
        j1 = j.clamp(1, k - 2)
        a, b, e = (line.gather(1, (j1 + o)[:, None])[:, 0] for o in (-1, 0, 1))
        return ax[j1] + (ax[1] - ax[0]) * (0.5 * (a - e) / (a - 2 * b + e).clamp_min(1e-9)).clamp(-1, 1)

    r = torch.arange(B, device=DEV)
    return torch.stack([refine(c[r, iy], ix), refine(c[r, :, ix], iy)], -1).norm(dim=-1)


@torch.no_grad()
def evaluate(model, probe, n=128, seed=123, size=112):
    """On arms and strokes never trained on: how close is the predicted line to the drawn one?
    Half the strokes are random, half come from held-out real sketches."""
    model.eval()
    gen = torch.Generator(DEV).manual_seed(seed)
    z = sim.sample_arms(n, DEV, gen)
    _, cmd, pages = sim.sheets(n, 10, size, DEV, z=z, gen=gen)
    before = pages[:, -1].float() / 255
    c = torch.cat([sim.random_strokes(n // 2, DEV, gen), RealStrokes(held_out=True)(n - n // 2, gen)])
    pts, w, ink = sim.distort(c, z, gen=gen)
    after = torch.maximum(before, sim.render(pts, w, ink, size))
    e0, e1 = model.encode(sim.photo(before, gen)), model.encode(sim.photo(after, gen))
    out = {}
    base = probe(e0)
    want = sim.ideal(c, size)
    for name, zz in (("jepa", z), ("jepa_wrong_arm", z.roll(1, 0))):
        p = model.predict(e0, c, zz)
        err, ok = line_error(probe(p) - base, pts, ink)
        out[name] = err.median().item()
        out[name + "_seen"] = ok.float().mean().item()
        off = offset_error(model, p, before, pts, w, ink, gen)
        out[name + "_offset"], out[name + "_offset_real"] = off.median().item(), off[n // 2:].median().item()
        out[name + "_latent"] = (F.mse_loss(p, e1) / F.mse_loss(e0, e1)).item()
    miss = (pts - sim.bezier(c)).mean(1).norm(dim=-1) * sim.PAGE_MM
    out["as_commanded_offset"], out["as_commanded_offset_real"] = miss.median().item(), miss[n // 2:].median().item()
    out["true_after_offset"] = offset_error(model, e1, before, pts, w, ink, gen).median().item()
    out["probe_on_real_after"] = line_error(probe(e1) - base, pts, ink)[0].median().item()
    out["as_commanded"] = line_error(want, pts, ink)[0].median().item()
    out["emb_std"] = e1.std(0).mean().item()
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--pool", type=int, default=256)
    ap.add_argument("--strokes", type=int, default=24)
    ap.add_argument("--refresh", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--sigreg", type=float, default=0.05)
    ap.add_argument("--enc-depth", type=int, default=4)
    ap.add_argument("--pred-depth", type=int, default=5)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--pred-dim", type=int, default=256)
    ap.add_argument("--picture", action="store_true", help="show the predictor the commanded stroke as a picture")
    ap.add_argument("--latent", type=int, default=32)
    ap.add_argument("--encoder", default="local", choices=["local", "vit"])
    ap.add_argument("--every", type=int, default=500)
    a = ap.parse_args()
    torch.manual_seed(0)
    out = Path("runs") / a.name
    out.mkdir(parents=True, exist_ok=True)
    model = CanvasJEPA(a.size, dim=a.dim, latent=a.latent, encoder=a.encoder, picture=a.picture, enc_depth=a.enc_depth, pred_dim=a.pred_dim, pred_depth=a.pred_depth).to(DEV)
    probe = Probe(a.size, a.latent).to(DEV)
    reg = SIGReg().to(DEV)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters on {DEV}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.02, betas=(0.9, 0.95))
    popt = torch.optim.AdamW(probe.parameters(), lr=1e-3)
    sched = lambda s: min(1, (s + 1) / 300) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    pool, t0, log = Pool(a.pool, a.strokes, a.size), time.time(), []
    for step in range(a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = a.lr * sched(step)
        pool.refresh(a.refresh)
        before, after, cmd, z = pool.batch(a.batch)
        amp = torch.autocast("cuda", torch.bfloat16, enabled=DEV == "cuda")
        with amp:
            e = model.encode(torch.cat([sim.photo(before), sim.photo(after)]))
            e0, e1 = e.float().chunk(2)
            p = model.predict(e0, cmd, z).float()
        # tokens the stroke changed are few, so give them half of the loss
        ch = F.max_pool2d((after - before)[:, None], a.size // 14).flatten(1) > 0.2
        se = (p - e1).square().mean(-1)
        pred = 0.5 * se.mean() + 0.5 * (se * ch).sum() / ch.sum().clamp_min(1)
        if a.encoder == "local":  # only patches with ink, all positions together
            x = torch.cat([e0, e1])[F.max_pool2d(torch.cat([before, after])[:, None], a.size // 14).flatten(1) > 0.2]
            sig = reg(x[torch.randint(len(x), (512,), device=DEV)][None])
        else:
            pos = torch.randperm(e0.size(1), device=DEV)[:24]
            sig = reg(torch.cat([e0, e1])[:, pos].transpose(0, 1))
        loss = pred + a.sigreg * sig
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ink = torch.cat([before, after])
        rec = probe(e.detach().float())
        pl = ((rec - ink).square() * (1 + 9 * (ink > 0.2))).mean()
        popt.zero_grad(set_to_none=True)
        pl.backward()
        popt.step()
        if step % a.every == 0:
            m = dict(step=step, sec=round(time.time() - t0), pred=pred.item(), sigreg=sig.item(), probe=pl.item(),
                     **evaluate(model, probe, size=a.size))
            log.append(m)
            print(json.dumps({k: round(v, 3) for k, v in m.items()}), flush=True)
            (out / "log.json").write_text(json.dumps(dict(args=vars(a), wide_play=sim.WIDE, log=log), indent=1))
            torch.save(dict(model=model.state_dict(), probe=probe.state_dict(), cfg=model.cfg, args=vars(a), wide_play=sim.WIDE), out / "wm.pt")


if __name__ == "__main__":
    main()
