"""Photo in, strokes out: a (32, 4, 2) .npy in drawing order and a preview picture for each photo.

  python sample.py --ckpt runs/artist/artist.pt --out drawings rex.jpg [more.jpg] [--crop 0.1,0,0.9,0.8]

The photo should be square and mostly pet: faces drawn small turn into scribble. --crop gives left,
top, right, bottom as fractions; without it the middle square is used. Several drawings are made per
photo and the one closest to all the others is kept, which drops the odd failure.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import torch

from data import draw, overlay, trim
from model import Artist, Encoder, line_distance, sample


def square(img, crop=None):
    h, w = img.shape[:2]
    if crop:
        l, t, r, b = crop
        img = img[int(t * h):int(b * h), int(l * w):int(r * w)]
        h, w = img.shape[:2]
    s = min(h, w)
    img = img[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
    return cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA if s > 224 else cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8, help="drawings to choose from")
    ap.add_argument("--guidance", type=float, default=1.0, help="use the best dist_mm_g value in the training log")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--crop", type=lambda s: [float(v) for v in s.split(",")])
    ap.add_argument("--encoder", help="local folder, if not the name stored in the checkpoint")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    k = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    model = Artist(**k["cfg"])
    model.load_state_dict(k["ema"])
    model = model.to(a.device).eval()
    enc = Encoder(a.encoder or k["encoder"]).to(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in a.photos:
        raw = cv2.imread(p)
        if raw is None:
            print(f"cannot read {p}")
            continue
        img = square(raw[..., ::-1], a.crop)
        feats = enc(torch.from_numpy(img.copy()).permute(2, 0, 1)[None].float().to(a.device) / 255)
        gen = torch.Generator(a.device).manual_seed(a.seed)
        c = sample(model, feats.repeat(a.n, 1, 1), a.steps, a.guidance, gen)
        far = torch.stack([line_distance(c, c[i:i + 1].expand_as(c)) for i in range(a.n)]).mean(1)
        best = trim(c[far.argmin()].float().cpu().numpy())
        np.save(out / f"{Path(p).stem}.npy", best)
        gray = cv2.cvtColor(draw(best), cv2.COLOR_GRAY2RGB)
        cv2.imwrite(str(out / f"{Path(p).stem}.png"), np.concatenate([img, gray, overlay(img, best)], 1)[..., ::-1])
        print(f"{p}: {best.shape}, spread between drawings {far.mean():.1f} mm")


if __name__ == "__main__":
    main()
