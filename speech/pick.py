"""Best of several: which sketch looks most like the request? SigLIP 2 (Apache 2.0) decides. It is not the judge of evaluate.py (CLIP),
and it never sees which animal list the judge uses."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import net  # noqa: F401  sets the import path for the next line
from data import curve  # ../artist

HERE = Path(__file__).resolve().parent.parent / "runs/speech/picker"      # a 16-bit copy, half the size, if there is one
NAME = str(HERE) if HERE.exists() else "google/siglip2-so400m-patch14-384"


def quick(ctrl, side, width_mm=1.2, more=2):
    """Black lines on a white page (side, side) uint8, by OpenCV: a hundred times faster than the simulator's renderer."""
    page, big = np.full((side * more,) * 2, 255, np.uint8), side * more
    p = np.round(curve(np.asarray(ctrl, np.float32)) * big * 16).astype(np.int32)
    cv2.polylines(page, list(p), False, 0, max(1, round(width_mm / 120 * big)), cv2.LINE_AA, 4)
    return cv2.resize(page, (side, side), interpolation=cv2.INTER_AREA)


class Picker:
    def __init__(self, device, name=NAME):
        from transformers import AutoModel, AutoTokenizer
        self.dtype = torch.float32 if device == "cpu" else torch.float16
        self.net = AutoModel.from_pretrained(name, dtype=self.dtype).to(device).eval().requires_grad_(False)
        self.tok, self.device, self.side = AutoTokenizer.from_pretrained(name), device, self.net.config.vision_config.image_size

    @torch.no_grad()
    def fit(self, drawings, texts):
        """drawings: list of (strokes, count), one text each -> how well each fits its text (N,)."""
        unit = lambda x: F.normalize(getattr(x, "pooler_output", x).float(), dim=-1)
        every = list(dict.fromkeys(texts))
        t = self.tok([f"a simple line drawing of {s}." for s in every], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        words = unit(self.net.get_text_features(input_ids=t["input_ids"].to(self.device)))
        out = []
        for i in range(0, len(drawings), 32):
            page = np.stack([quick(c[:int(k)], self.side) if int(k) else np.full((self.side,) * 2, 255, np.uint8) for c, k in drawings[i:i + 32]])
            x = torch.from_numpy(page).to(self.device)[:, None].expand(-1, 3, -1, -1).to(self.dtype) / 127.5 - 1
            w = words[[every.index(s) for s in texts[i:i + 32]]]
            out.append((unit(self.net.get_image_features(pixel_values=x)) * w).sum(-1).cpu())
        return torch.where(torch.tensor([int(k) > 0 for _, k in drawings]), torch.cat(out), -1.0)  # an empty page fits nothing
