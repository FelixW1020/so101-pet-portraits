"""Train the artist. The same file runs the Mac smoke test and the real run on a CUDA machine.

  smoke: python train.py --data PREP --overfit 8 --steps 1500 --batch 16 --out runs/smoke
  real:  python train.py --data PREP_TRAIN --val PREP_VAL --steps 150000 --batch 256 --out runs/artist
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script's folder out

import cv2
import numpy as np
import torch

from data import Sketches, draw, overlay
from model import Artist, Encoder, flow_loss, line_distance, sample


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder made by data.py prepare")
    ap.add_argument("--val", help="prepared folder never trained on")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overfit", type=int, default=0, help="train on this many samples only, without augmentation")
    ap.add_argument("--encoder", default="facebook/dinov2-small", help="Hugging Face name or local folder")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from OUT/last.pt")
    return ap.parse_args()


@torch.no_grad()
def evaluate(model, enc, d, path, n=64):
    """Loss with fixed noise, and how close sampled drawings come to the reference. `other` is the same
    distance to a different photo's sketch: a model that ignores the photo scores the same on both.
    Pictures show photo | reference | drawing | drawing on the photo, at guidance 1."""
    model.eval()
    idx = torch.from_numpy(np.linspace(0, len(d) - 1, min(n, len(d))).astype(int)).to(d.device)
    img, ctrl = d.batch(idx)
    feats = enc(img)
    loss = np.mean([flow_loss(model, feats, ctrl, 0, torch.Generator(d.device).manual_seed(s)).item() for s in range(4)])
    draws = {g: sample(model, feats, guidance=g, gen=torch.Generator(d.device).manual_seed(0)) for g in (1, 1.5, 2.5)}
    dist = {f"dist_mm_g{g}": round(line_distance(o, ctrl).mean().item(), 2) for g, o in draws.items()}
    out = draws[1]
    other = line_distance(out, ctrl.roll(1, 0)).mean().item()
    rows = []
    for i in range(min(8, len(idx))):
        ph = (img[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        a, b = out[i].float().cpu().numpy(), ctrl[i].cpu().numpy()
        rows.append(np.concatenate([ph, cv2.cvtColor(draw(b), cv2.COLOR_GRAY2RGB), cv2.cvtColor(draw(a), cv2.COLOR_GRAY2RGB), overlay(ph, a)], 1))
    if len(rows) % 2:
        rows.append(np.full_like(rows[0], 255))
    half = len(rows) // 2
    cv2.imwrite(str(path), np.concatenate([np.concatenate(rows[:half]), np.concatenate(rows[half:])], 1)[..., ::-1])
    model.train()
    return dict(eval_loss=round(float(loss), 4), **dist, other_mm=round(other, 2))


def main():
    a = parse()
    torch.manual_seed(a.seed)
    out, dev = Path(a.out), a.device
    out.mkdir(parents=True, exist_ok=True)
    cuda = dev.startswith("cuda")
    if cuda:
        torch.set_float32_matmul_precision("high")
    index = None
    if a.overfit:
        n = len(json.loads((Path(a.data) / "meta.json").read_text())["items"])
        index = np.linspace(0, n - 1, a.overfit).astype(int)
    train = Sketches(a.data, dev, index)
    val = Sketches(a.val, dev) if a.val else train
    enc = Encoder(a.encoder).to(dev)
    model = Artist(enc.dim, a.dim, a.depth, a.dim // 64, drop=0.0 if a.overfit else a.drop).to(dev)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), a.lr, betas=(0.9, 0.99), weight_decay=0.01)
    warm = min(1000, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps)))))
    start = 0
    if a.resume and (out / "last.pt").exists():
        k = torch.load(out / "last.pt", map_location=dev, weights_only=True)
        model.load_state_dict(k["model"]), ema.load_state_dict(k["ema"]), opt.load_state_dict(k["opt"]), sched.load_state_dict(k["sched"])
        start = k["step"]
    print(f"{len(train)} samples, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M trained weights, {dev}, from step {start}", flush=True)
    fixed = None
    if a.overfit:  # nothing changes between steps, so encode the photos once
        fixed = enc(train.batch(torch.arange(len(train), device=dev))[0])
    log = open(out / "log.jsonl", "a")
    total, t0 = 0.0, time.time()
    for step in range(start + 1, a.steps + 1):
        i = torch.randint(len(train), (a.batch,), device=dev)
        if fixed is not None:
            feats, ctrl = fixed[i], train.ctrl[i]
        else:
            img, ctrl = train.batch(i, augment=True)
            feats = enc(img)
        loss = flow_loss(model, feats, ctrl)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - min(a.ema, (step + 1) / (step + 10)))
        total += loss.detach()
        row = {}
        if step % a.log_every == 0:
            row = dict(step=step, loss=round(total.item() / a.log_every, 4), steps_per_s=round(a.log_every / (time.time() - t0), 2))
            if cuda:
                row["gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            if not math.isfinite(row["loss"]):
                raise SystemExit(f"loss is {row['loss']} at step {step}")
            total = 0.0
        if step % a.eval_every == 0 or step == a.steps:
            row |= dict(step=step) | evaluate(ema, enc, val, out / f"eval_{step:06d}.png")
            torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step), out / "last.pt")
            torch.save(dict(ema=ema.state_dict(), cfg=model.cfg, encoder=a.encoder, step=step), out / "artist.pt")
        if row:
            print(json.dumps(row), file=log, flush=True)
            print(row, flush=True)
            t0 = time.time()


if __name__ == "__main__":
    main()
