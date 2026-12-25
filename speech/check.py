"""Which animal does a picture show? SigLIP 2 (Apache 2.0) ranks the right one among the 120. Runs on the rented GPU.

    python check.py FOLDER          # reads items.jsonl, writes check.jsonl; run again to continue

trace.py then throws out pictures whose animal ranks below MAX_RANK. The artist is scored later by CLIP, another model.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from animals import ANIMALS, article  # noqa: E402

NAME = "google/siglip2-so400m-patch14-384"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    import cv2
    import torch
    from transformers import AutoModel, AutoTokenizer
    root = Path(a.folder)
    out = root / "check.jsonl"
    done = {json.loads(s)["id"] for s in open(out)} if out.exists() else set()
    items = [it for it in map(json.loads, open(root / "items.jsonl")) if it["id"] not in done]
    print(len(items), "pictures to check", flush=True)
    if not items:
        return
    net = AutoModel.from_pretrained(NAME, dtype=torch.float16).to("cuda").eval()
    unit = lambda x: torch.nn.functional.normalize(getattr(x, "pooler_output", x).float(), dim=-1)
    words = AutoTokenizer.from_pretrained(NAME)([f"a simple line drawing of {article(w)}." for w in ANIMALS], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
    with torch.no_grad():
        every = unit(net.get_text_features(input_ids=words["input_ids"].to("cuda")))
    row = {n: i for i, n in enumerate(ANIMALS)}
    # grey pictures, so one channel is resized and repeated
    load = lambda it: torch.from_numpy(cv2.resize(cv2.imread(str(root / it["file"]), 0), (384, 384), interpolation=cv2.INTER_AREA))
    log, pool, t0 = open(out, "a"), ThreadPoolExecutor(4), time.time()
    for k in range(0, len(items), a.batch):
        part = items[k:k + a.batch]
        x = torch.stack(list(pool.map(load, part))).to("cuda")[:, None].expand(-1, 3, -1, -1).half() / 127.5 - 1
        with torch.no_grad():
            fit = unit(net.get_image_features(pixel_values=x)) @ every.T
        right = fit[torch.arange(len(part)), [row[it["animal"]] for it in part]]
        for it, r in zip(part, (1 + (fit > right[:, None]).sum(1)).tolist()):
            print(json.dumps(dict(id=it["id"], rank=r)), file=log)
        log.flush()
        if k // a.batch % 100 == 0:
            print(f"{k + len(part)} of {len(items)}, {(time.time() - t0) / (k + len(part)):.3f} s each", flush=True)


if __name__ == "__main__":
    main()
