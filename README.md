# An SO-101 arm that learns to draw pets

Work in progress. The goal: give a low-cost SO-101 robot arm a photo of any pet, and it draws the pet, **without anyone
recording drawing demonstrations**. It should get better from its own drawings.

**Status, 24 December 2026: first dog on the real iPad.** The arm finds the page by tapping it. It has drawn a circle and then a
whole dog: 32 strokes in 4 minutes, recognisable but boxy, about 2 mm off the wanted lines and 6 mm at worst. The strokes came
from an existing sketch, not yet from a photo, and nothing is learned from the real drawings so far.

<img src="docs/img/11_first_dog_photo.jpg" width="640" alt="the SO-101 arm holding an Apple Pencil above an iPad that shows its boxy line drawing of a standing dog">

The arm and its first dog. Many curves became straight lines, mostly because the motor in the arm's base sticks
([the drawing alone](docs/img/10_first_dog.png)). Before it came the circles:

![three attempts at a circle: two stopped early, the third finished](docs/img/09_first_circles.png)

Blue is the circle asked for, black is what the iPad received. What made the difference: stiffer motors, then drawing three
times faster. The whole evening, mistakes included, is at the end of the [notebook](NOTEBOOK.md).

![the page the iPad shows: a drawing square and six ArUco tags](docs/img/06_ipad_page.png)

## How it is meant to work

1. **Artist** ([artist/](artist)): a photo goes in, 32 pen strokes come out. The code passes a small smoke test. It has not
   been trained for real.
2. **Finding the iPad** ([ipad/](ipad), [arm/ipad.py](arm/ipad.py)): the camera sees six ArUco tags on the screen, then the
   arm taps five points and the iPad reports where each tap landed.
3. **Drawing** ([arm/](arm)): the arm's own joint sensors correct the pen while it draws, and the iPad records every stroke.
4. **Learning**: compare what was asked with what was drawn, and correct the next drawing. A JEPA world model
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
| [artist/](artist) | Photo to strokes |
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
```

Commands that move the arm refuse to run without `--i-may-move-the-arm`. The limits in them were chosen for one particular
arm: check them before using them on yours.

The first look at the iPad also needs a rough camera calibration, `projects/hand_video/camera.json`, which is not public yet.

**Data:** the pet sketches used for training and testing come from ControlSketch (SwiftSketch). It states no licence, so its
data is not included here. The dog above is the arm's own drawing of one of those sketches.
