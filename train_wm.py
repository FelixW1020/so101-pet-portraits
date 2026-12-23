"""Train the canvas JEPA in simulation. Pages are made on the fly; nothing is stored.

    python train_wm.py --name mac_small --steps 4000                 # Mac
    python train_wm.py --name full --size 224 --batch 256 ...        # GPU
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import sim
from model import CanvasJEPA, Probe, SIGReg

DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class Pool:
    """A rolling set of simulated sheets; a few are replaced every step."""

    def __init__(self, sheets, strokes, size):
        self.T, self.size = strokes, size
        parts = [sim.sheets(32, strokes, size, DEV) for _ in range(sheets // 32)]
        self.z, self.cmd, self.pages = (torch.cat(p) for p in zip(*parts))
        self.at = 0

    def refresh(self, n):
        z, cmd, pages = sim.sheets(n, self.T, self.size, DEV)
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
def evaluate(model, probe, n=128, seed=123, size=112):
    """On arms never trained on: how close is the predicted line to the drawn one?"""
    model.eval()
    gen = torch.Generator(DEV).manual_seed(seed)
    z = sim.sample_arms(n, DEV, gen)
    _, cmd, pages = sim.sheets(n, 10, size, DEV, z=z, gen=gen)
    before = pages[:, -1].float() / 255
    c = sim.random_strokes(n, DEV, gen)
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
        out[name + "_latent"] = (F.mse_loss(p, e1) / F.mse_loss(e0, e1)).item()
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
    ap.add_argument("--every", type=int, default=500)
    a = ap.parse_args()
    torch.manual_seed(0)
    out = Path("runs") / a.name
    out.mkdir(parents=True, exist_ok=True)
    model = CanvasJEPA(a.size, dim=a.dim, enc_depth=a.enc_depth, pred_dim=a.pred_dim, pred_depth=a.pred_depth).to(DEV)
    probe = Probe(a.size).to(DEV)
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
            (out / "log.json").write_text(json.dumps(log, indent=1))
            torch.save(dict(model=model.state_dict(), probe=probe.state_dict(), cfg=model.cfg, args=vars(a)), out / "wm.pt")


if __name__ == "__main__":
    main()
