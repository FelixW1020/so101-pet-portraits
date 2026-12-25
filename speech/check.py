"""Throws out pictures of the wrong animal or with two heads, before they are traced. Runs on the rented GPU.

    python check.py FOLDER          # reads items.jsonl, writes check.jsonl; run again to continue

Two models, neither of them the CLIP that scores the artist later: Qwen3-VL 4B (Apache 2.0) answers yes or no, and SigLIP 2
(Apache 2.0) says how well each of the 120 animals fits. `good` in this file holds the rule; it was set on pictures judged by eye.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from animals import ANIMALS, article, names  # noqa: E402

ASK = {"right": "This is a simple line drawing without colour. Can you clearly recognise it as {}? Answer yes or no.",
       "heads": "Look at both ends of this animal's body. Does this drawing show a mistake, such as a second head, two faces, or a head at each end? Answer yes or no."}


def good(c):
    return c["right"] > 0.5 and c["heads"] < 0.5 and c["rank"] <= 5


def noun(item):
    """What the text calls the animal: "axolotl", not "salamander"."""
    low = f" {item['text'].lower()} "
    return next((w for w in names() if f" {w} " in low), item["animal"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor
    root = Path(a.folder)
    items = [json.loads(s) for s in open(root / "items.jsonl")]
    out = root / "check.jsonl"
    done = {json.loads(s)["id"] for s in open(out)} if out.exists() else set()
    items = [it for it in items if it["id"] not in done]
    print(len(items), "pictures to check", flush=True)
    if not items:
        return
    pv = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Instruct")
    pv.tokenizer.padding_side = "left"
    vlm = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3-VL-4B-Instruct", dtype=torch.bfloat16).to("cuda").eval()
    ps = AutoProcessor.from_pretrained("google/siglip2-so400m-patch14-384")
    sig = AutoModel.from_pretrained("google/siglip2-so400m-patch14-384", dtype=torch.float16).to("cuda").eval()
    yes, no = ([pv.tokenizer.encode(w, add_special_tokens=False)[0] for w in ws] for ws in (("yes", "Yes"), ("no", "No")))
    unit = lambda x: torch.nn.functional.normalize(getattr(x, "pooler_output", x).float(), dim=-1)

    @torch.no_grad()
    def text(words):
        t = ps(text=[f"a simple line drawing of {article(w)}." for w in words], padding="max_length", max_length=64, return_tensors="pt").to("cuda")
        return unit(sig.get_text_features(**t))
    every, row = text(list(ANIMALS)), {n: i for i, n in enumerate(ANIMALS)}
    load = lambda it: Image.open(root / it["file"]).convert("RGB")
    log, pool, t0 = open(out, "a"), ThreadPoolExecutor(4), time.time()
    for k in range(0, len(items), a.batch):
        part = items[k:k + a.batch]
        pics = list(pool.map(load, part))
        rows = [dict(id=it["id"]) for it in part]
        with torch.no_grad():
            for q, words in ASK.items():
                chats = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": words.format(article(noun(it)))}]}] for it in part]
                t = pv(text=[pv.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats], images=pics, padding=True, return_tensors="pt").to("cuda")
                p = vlm(**t, logits_to_keep=1).logits[:, -1].float().softmax(-1)
                y, n = p[:, yes].sum(1), p[:, no].sum(1)
                for r, v in zip(rows, (y / (y + n)).tolist()):
                    r[q] = round(v, 3)
            im = unit(sig.get_image_features(**ps(images=pics, return_tensors="pt").to("cuda", torch.float16)))
            fit = im @ every.T
        for r, it, f in zip(rows, part, fit):
            r["rank"] = int((f > f[row[it["animal"]]]).sum()) + 1
            print(json.dumps(r), file=log)
        log.flush()
        if k // a.batch % 50 == 0:
            print(f"{k + len(part)} of {len(items)}, {(time.time() - t0) / (k + len(part)):.3f} s each", flush=True)


if __name__ == "__main__":
    main()
