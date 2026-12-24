# Artist: photo of a pet -> 32 pen strokes

23 December 2026. Code is in `artist/`: `data.py`, `model.py`, `train.py`, `sample.py`.
"Opened" below means I downloaded the file and read it. "Read" means I only read about it.

## For the world model: real strokes are curlier than the simulator's

`sim.random_strokes` never turns more than 69 degrees between control-point legs. 92% of the real cat and dog strokes do.

| 12,800 strokes each | Length, 5% / median / 95% | Sharpest control-point corner, median | Total turning of the line, median / 95% |
|---|---|---|---|
| cats and dogs | 11 / 27 / 52 mm | 153 deg | 176 / 304 deg |
| `random_strokes` | 6 / 18 / 50 mm | 48 deg | 50 / 104 deg |

A world model trained only on `random_strokes` will be asked about strokes unlike any it has seen.
Fix: mix real strokes into its training. `data/controlsketch/prep_catdog/strokes.npy` is (400, 32, 4, 2), already in page fractions and drawing order.
I did not change `sim.py`.

## 1. What ControlSketch contains

Opened: all 34,989 SVG sketches, all 3,000 validation files, and the first 3 MB of the train and test archives.
I have not seen the rest of train or test.

| File in the Drive folder | Size | Contents |
|---|---|---|
| `controlsketch_sketches.tar.gz` | 72 MB | 34,989 SVGs, `split/class/class_N.svg`, strokes only |
| `validation.tar.gz` | 413 MB | 3,000 `.npz`, photo and strokes |
| `train.tar.gz` | 2.06 GB | not downloaded; the start has the same layout |
| `test.tar.gz` | 2.33 GB | not downloaded; the start has the same layout |

Each `.npz` holds five plain arrays. None of the 3,000 has a pickled object, so `allow_pickle=False` works.

| Key | Type | Meaning |
|---|---|---|
| `image` | bytes | 512 x 512 JPEG |
| `mask` | uint8 (512, 512) | the animal; can be used to swap the background |
| `attn_map` | float32 (512, 512) | where the generator looked for the object; unused here |
| `caption` | text | e.g. "a dog sitting on a white background" |
| `svg_32s` | text | the sketch, same text as the SVG archive (120 of 120 checked) |

- **Strokes:** every sketch has exactly 32 cubic Bezier paths, all black, width 5, opacity 1.
- **Coordinates:** pixels on a 512 canvas, x right, y down. Dividing by 512 gives our page fractions.
- **Off the page:** 4.4% of strokes have a control point outside the canvas, and 1.5% leave it with ink. `data.py` cuts every stroke at a 4.8 mm margin.
- **Stroke length on our 12 cm page:** median 28 mm; 5% are under 11 mm and 5% over 58 mm.

Classes, counted from the archive listing:

- **Train (15 classes, 14,999 sketches) and validation (the same 15, 200 each):** angel, astronaut (999 in train), bear, bicycle, car, **cat**, chair, crab, **dog**, **fish**, **horse**, **rabbit**, robot, sculpture, woman. 1,000 each in train.
- **Test (85 other classes, 16,990 sketches, 200 each; mermaid has 190).** Animals: ant, bee, butterfly, camel, cow, deer, dolphin, duck, elephant, flamingo, giraffe, kangaroo, lion, lobster, octopus, parrot, pig, shark, sheep, spider, squirrel, tiger, whale, zebra.
- So the paper's "35,000 pairs, 100 classes, 32 curves" holds. Cats and dogs: 1,200 each. No hamster, guinea pig, lizard, snake or turtle.

What the pictures showed (`artist/samples.png`, not published: the dataset states no licence): strokes sit on the photos in all 12 samples.
The backgrounds are plain studio backdrops or empty landscapes, not white as the captions say.
Close-up faces draw well. Small full-body animals get a cramped, scribbled face.

### Licence

- **Dataset:** no licence found in the Drive folder listing, the archives I opened, the README or the repo (GitHub reports none).
- **Project website:** CC BY-SA 4.0, but the wording covers "this website".
- **Paper:** CC BY-NC-SA 4.0.
- With no licence stated, the safe reading is private research use. Ask the authors before publishing a model trained on it or the data itself.

### Released weights

SwiftSketch's trained weights are public, linked from its README: `sketch-diffusion.zip` (358 MB) and `refinement-network.zip` (356 MB).
I read only the zip index: each has a 154 MB `.pt`, an optimizer file and `args.json`. I did not download or load them.
They carry no licence either. They would make a useful baseline to compare against.

## 2. Drawing order

Rule (`draw_order` in `data.py`): draw next the stroke that adds the most new line.
Line on the animal's outline counts three times, and line on top of existing ink counts nothing.
This gives the silhouette first, then big inner shapes, then the face and doubled lines.

Measured on 100 cats and 100 dogs:

| Order | Outline covered after 8 strokes | after 16 | All ink covered after 8 | after 16 | Pen-up travel |
|---|---|---|---|---|---|
| **this rule** | **75%** | **93%** | **46%** | **77%** | 1.34 m |
| as in the file | 69% | 91% | 39% | 65% | 1.19 m |
| most outline first | 65% | 91% | 35% | 61% | 1.23 m |
| longest first | 52% | 79% | 45% | 72% | 1.28 m |
| random | 37% | 64% | 41% | 69% | 1.30 m |

- A viewer recognises the animal early, and a drawing stopped halfway still looks like one.
- The face comes last, so the planner can place it relative to the outline as really drawn.
- Each stroke starts at the end nearer the top left, where `sim.py` says the arm arrives from.
- The order does not help the model: a given position in the list varies by about 24 mm under every order.

## 3. The model

- **Encoder:** DINOv2 small, frozen (Apache-2.0, 88 MB). It gives 256 patches a photo, each joining a middle and the last layer.
- **Trained part:** a transformer with 21.1M weights. Its 32 stroke tokens look at each other and at the patches.
- **Method:** flow matching. It starts from random points and moves them to a sketch, so it commits to one drawing where plain regression averages several into a tangle.
- **Loss:** squared error on the control points and on points along the curve, because different control points can trace nearly the same line.
- **Augmentation:** mirror, turn, scale, shift, colours, and a new background behind the animal in 70% of samples. The drawing is enlarged to fill 65-100% of the page, because small faces turn into scribble.
- **At drawing time:** `sample.py` makes 8 drawings and keeps the one closest to the others.

## 4. Smoke test on the Mac

8 samples, 2,000 steps, batch 16, about 7 minutes. Picture: `artist/smoke_test.png`, not published for the same reason (photo, reference, drawing, drawing on the photo).

- Drawings land 0.18 mm from their own reference and 3.1 mm from another photo's.
- This shows that the code learns and follows the photo. It says nothing about pets it has not seen: on a real beagle photo the output is a scribble, as expected.
- Also run briefly: training with augmentation and a validation set, resuming, `sample.py` on real photos, and the 16-bit path (on the CPU). Nothing has run on CUDA.

Tried and fixed:

| Problem | Cause | Fix |
|---|---|---|
| Drawings about 2% too big, 0.9 mm off | guidance 2.0 pushes strokes past the target | default is now 1.0; the training log scores 1, 1.5 and 2.5 |
| 50 sampling steps worse than 10 (0.36 against 0.17 mm) | training almost never saw times above 0.95 | 20% of times are now uniform; both give 0.18 mm |
| Would have lost about 0.2 mm on CUDA | 16-bit maths applied to stroke positions | 16-bit now only inside the networks |

Guidance may still help on unseen photos (SwiftSketch uses 2.5). Choose it from the `dist_mm_g...` columns of the real run.

## 5. The real run

On a rented CUDA machine, in a folder holding `sim.py` and `artist/`:

```bash
pip install torch torchvision transformers numpy opencv-python-headless
mkdir -p data
get() { curl -L --fail -o "$2" "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t"; }
get 1hpecrM7Uv7_BpwkS_RE1RLyXpNdGwcd7 data/train.tar.gz
get 1_07P6QcSqBSq1sYuaGaHT1kE4gLL8H0w data/validation.tar.gz
python -I artist/data.py prepare --src data/train.tar.gz --out data/prep_train
python -I artist/data.py prepare --src data/validation.tar.gz --out data/prep_val
python -I artist/train.py --data data/prep_train --val data/prep_val --steps 150000 --batch 256 --out artist/runs/artist
```

Add `--resume` to continue after a stop. All of these are estimates, not measurements:

- **GPU memory:** about 10 GB at batch 256, of which 3 GB is the training set held on the card. Take a 24 GB card. The log prints the real figure (`gpu_gb`).
- **Time:** 3-6 hours on an A100 or RTX 4090. Basis: 13.8 GFLOP a sample (counted), so 3.5 TFLOP a step; at a sustained 40 TFLOP/s that is 0.09 s a step, or 3.7 hours. Read `steps_per_s` after 1,000 steps and correct this.
- **For comparison:** SwiftSketch took about six days on one A100 for 400,000 steps of 32 samples (12.8M in all). This run is 38.4M samples. It skips their rasterised-image loss and uses bigger batches.
- **Disk:** about 7 GB (2.5 GB archives, 3.7 GB prepared, 0.4 GB checkpoints). Take 20 GB.
- **Preparing the data:** about 7 minutes, from 37 files a second on the Mac.

Whether 150,000 steps is right is unknown. Watch `eval_loss`, and stop if it rises.

## 6. Real photos for testing

| Set | What | Licence |
|---|---|---|
| **Oxford-IIIT Pet** (use this) | 7,390 photos, 37 cat and dog breeds, with head boxes and outlines | CC BY-SA 4.0; copyright stays with the photo owners |
| AFHQ | about 5,000 cats and 5,000 dogs, faces only, 512 px; 500 of each are a test set | CC BY-NC 4.0, non-commercial |
| Open Images | many animals beyond cats and dogs | photos listed as CC BY 2.0, "verify the license for each image yourself" |

- I could not read the licence pages for Stanford Dogs or COCO.
- These sets have no reference sketches, so judge by eye, or by whether a classifier names the animal in the drawing.
- 148 Oxford photos (4 a breed) are in `data/controlsketch/web/pets/oxford_pets_sample/`.

## Files and downloads

About 1.4 GB downloaded in all, under the 3 GB cap. 792 MB of that was an accident: I asked the Oxford server for the first 8 MB and it sent the whole archive. I kept 148 photos and deleted the rest.
`data/controlsketch/` now holds 682 MB: `dl/` (the two archives), `encoders/`, `prep_catdog/` and `web/`.

SHA-256: sketches `4ddb666b38080249237de9c9d3d1ed88f0895126e9d19fd42e207f8cf01a0d3a`, validation `56ac52cc18b0c033f045bbd80ec2830257ad08acabad4f0a3bef7691c6e9f49e`.
