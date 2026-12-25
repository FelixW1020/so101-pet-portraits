"""Descriptions -> line drawings, with FLUX.2 klein 4B (Apache 2.0). Runs on the rented GPU.

    python make.py --out DIR --per-animal 30 --animals dog,cat     # a trial
    python make.py --out DIR --per-animal 300                      # everything; run again to continue

DIR gets pictures and items.jsonl, which trace.py turns into strokes. UNSEEN animals are left out: they go to
their own folder with --unseen, for the rival that traces a fresh picture, and are never trained on.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from animals import ANIMALS, UNSEEN, descriptions  # noqa: E402
from hints import hint  # noqa: E402

MODEL = "black-forest-labs/FLUX.2-klein-4B"
# Three wordings, compared in the trial by how many pictures survive the tracing and by looking at them.
BANS = "Nothing filled in black except the eyes and nose. No shading, no hatching, no fur texture, no grey, no background, no ground, no text, no frame, no colour."
STYLES = {
    "few": "A very simple line drawing of {}, drawn with fewer than 20 lines{}. One animal with one head, whole body, centered with a white margin on all "
           "sides. Closed unbroken bold black outlines of even thickness on pure white. Solid black dots for eyes. " + BANS,
    "icon": "Minimalist one-weight line icon of {}{}. One single animal with exactly one head, whole body, centered, wide white margin. Long smooth unbroken "
            "black strokes on pure white, only the essential contours and the marks that identify the animal, solid black dot eyes. " + BANS,
    "pen": "A confident sketch of {}{}, by an illustrator who uses as few pen strokes as possible. Natural proportions, one animal with one head, whole body, "
           "centered, white margin on all sides. Thick black marker lines on pure white paper, dot eyes. " + BANS,
}


def prompt(style, animal, text):
    h = hint(animal, text)
    return STYLES[style].format(text, f", with {h}" if h else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-animal", type=int, default=300)
    ap.add_argument("--animals", help="comma list; default all but the unseen ones")
    ap.add_argument("--unseen", action="store_true", help="the 12 unseen animals instead")
    ap.add_argument("--texts", help="a file of JSON lines with animal and text, instead of made-up descriptions")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--style", default="few", choices=STYLES)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.texts:
        jobs = [(d["animal"], d["text"]) for d in map(json.loads, open(a.texts))]
    else:
        names = a.animals.split(",") if a.animals else UNSEEN if a.unseen else [n for n in ANIMALS if n not in UNSEEN]
        lists = {n: descriptions(n, a.per_animal, a.seed) for n in names}
        jobs = [(n, lists[n][i]) for i in range(a.per_animal) for n in names]  # stopped early, every animal has as many
    ids = [f"{i:05d}_{n.replace(' ', '-')}" for i, (n, _) in enumerate(jobs)]
    done = {json.loads(s)["id"] for s in open(out / "items.jsonl")} if (out / "items.jsonl").exists() else set()
    todo = [i for i in range(len(jobs)) if ids[i] not in done]
    print(f"{len(jobs)} pictures, {len(todo)} to make", flush=True)
    if not todo:
        return
    import torch
    from diffusers import Flux2KleinPipeline
    pipe = Flux2KleinPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    log, pool, t0, made = open(out / "items.jsonl", "a"), ThreadPoolExecutor(3), time.time(), 0
    for k in range(0, len(todo), a.batch):
        part = todo[k:k + a.batch]
        # the seed belongs to the picture, so a run that was stopped continues with the same pictures
        gens = [torch.Generator("cuda").manual_seed(zlib.crc32(f"{a.seed}-{ids[i]}".encode())) for i in part]
        pics = pipe(prompt=[prompt(a.style, *jobs[i]) for i in part], height=a.size, width=a.size, guidance_scale=1.0,
                    num_inference_steps=a.steps, generator=gens).images
        files = [f"{ids[i]}.png" for i in part]
        list(pool.map(lambda pf: pf[0].convert("L").save(out / pf[1]), zip(pics, files)))
        for i, f in zip(part, files):  # listed only once the file is whole
            print(json.dumps(dict(file=f, animal=jobs[i][0], text=jobs[i][1], id=ids[i])), file=log)
        log.flush()
        made += len(part)
        if made <= 4 * a.batch or k // a.batch % 20 == 0:
            s = (time.time() - t0) / made
            print(f"{made} of {len(todo)}, {s:.2f} s each, {s * (len(todo) - made) / 3600:.1f} h left, {torch.cuda.max_memory_allocated() / 1e9:.0f} GB", flush=True)


if __name__ == "__main__":
    main()
