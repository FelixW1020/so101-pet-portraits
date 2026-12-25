# An SO-101 arm that learns to draw pets

Work in progress. The goal: **say an animal out loud, and a low-cost SO-101 robot arm draws it**, without anyone recording drawing
demonstrations. (Until 24 December the plan was to start from a photo.)

**Status, 25 December 2026.**
- *Listening works:* Whisper runs on the Mac and understood 20 of 20 spoken requests.
- *The artist is being trained:* a model that turns a sentence into at most 32 pen strokes, for 120 animals. No results yet.
- *The arm draws, but boxily:* three dogs on a real iPad, the last in 3 min 21 s, 1.4 to 2.3 mm off the wanted lines (median) and 6 to 7 mm at worst. Those
  strokes came from an existing sketch. Speech, artist and arm have not run together yet.

<img src="docs/img/11_first_dog_photo.jpg" width="640" alt="the SO-101 arm holding an Apple Pencil above an iPad that shows its boxy line drawing of a standing dog">

The arm and its first dog. Many curves became straight lines, mostly because the motor in the arm's base sticks
([the drawing alone](docs/img/10_first_dog.png)). Before it came the circles:

![three attempts at a circle: two stopped early, the third finished](docs/img/09_first_circles.png)

Blue is the circle asked for, black is what the iPad received. What made the difference: stiffer motors, then drawing three
times faster. The whole evening, mistakes included, is at the end of the [notebook](NOTEBOOK.md).

![the page the iPad shows: a drawing square and six ArUco tags](docs/img/06_ipad_page.png)

## How it is meant to work

1. **Listening** ([speech/listen.py](speech/listen.py)): Whisper large-v3-turbo on the Mac. The sound never leaves it.
2. **Artist** ([speech/](speech)): a sentence goes in, at most 32 pen strokes come out. A flow-matching transformer (21M weights) reads the words through a
   frozen text encoder. It learns from pictures made by FLUX.2 klein 4B and traced into strokes ([trace.py](speech/trace.py)), with Google's Quick, Draw!
   doodles as a warm-up. Twelve animals are never trained on, and two simpler methods compete with it ([evaluate.py](speech/evaluate.py)).
3. **Finding the iPad** ([ipad/](ipad), [arm/ipad.py](arm/ipad.py)): the camera sees six ArUco tags on the screen, then the
   arm taps five points and the iPad reports where each tap landed.
4. **Drawing** ([arm/](arm)): the sketch is shown first, and the arm moves only after a yes and a typed "go" ([speech/talk.py](speech/talk.py)). The iPad
   records every stroke.
5. **Learning**: compare what was asked with what was drawn, and correct the next drawing. A JEPA world model
   ([model.py](model.py)) competes here with plain calibrations.

## What the simulation says so far

The JEPA is not needed for plain lines. Eight simulated arms each drew ten portraits in a row, one run per arm. Median distance
from the target over portraits 6 to 10:

| Method | Error |
|---|---|
| No correction | 1.10 mm |
| JEPA world model | 0.60 mm |
| Plain calibration | 0.53 mm |
| Calibration plus two numbers for gear play | 0.38 mm |
| Perfect knowledge of the arm | 0.28 mm |

![distance from the target over ten portraits](docs/img/04_marker_final.png)

A JEPA could still help with a real brush, if the bristles remember earlier strokes. [memory_test.py](memory_test.py) is
written to answer that from real brush strokes. That part is on hold while the arm draws on the iPad.

These numbers come from this project's own simulator, so they say what to try first, not how the real arm will do.

## Files

| Where | What |
|---|---|
| [NOTEBOOK.md](NOTEBOOK.md) | Everything tried, including what failed and why |
| [arm/](arm) | Planning, safety stops, finding the page. `check.py` tests all of it on a pretend arm |
| [ipad/](ipad) | The page for the iPad and its small server |
| [speech/](speech) | Speech to strokes: listening, training data, model, scoring, and the scripts for the rented GPU |
| [artist/](artist) | The earlier photo-to-strokes version, never trained for real; `speech/` builds on it |
| [sim.py](sim.py), [model.py](model.py), [train_wm.py](train_wm.py), [learn_sim.py](learn_sim.py) | The simulator, the JEPA, its training and the ten-portrait comparison |
| [docs/](docs) | Longer notes on the arm, the artist and the planner |

## Running it

The arm code borrows its motor driver from two other public repositories, so the folders have to lie like this:

```
so101/                        https://github.com/FelixW1020/so101
  projects/geometry_dash/     https://github.com/FelixW1020/so101-geometry-dash
  projects/pet_portraits/     this repository
```

Most scripts say how to run them at the top. These need no arm:

```
python arm/check.py rig           # the safety stops, on a pretend arm
python arm/check.py ipad small    # find a pretend iPad by touch and draw on it
python arm/ipad.py test           # the real iPad page, in a headless Chrome (needs Node)
python speech/test_trace.py       # pictures to strokes
python speech/test_train.py       # the artist's model and training, on made-up drawings
```

Commands that move the arm refuse to run without `--i-may-move-the-arm`. The limits in them were chosen for one particular
arm: check them before using them on yours.

The first look at the iPad also needs a rough camera calibration, `projects/hand_video/camera.json`, which is not public yet.

**Data:** the speech artist trains only on pictures from FLUX.2 klein 4B (Apache 2.0) and on Google's Quick, Draw! drawings (CC BY 4.0). The earlier experiments
used pet sketches from ControlSketch (SwiftSketch), which states no licence, so its data is not included here. The dog above is the arm's own drawing of one of those sketches.
