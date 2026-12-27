# An SO-101 arm that learns to draw pets

Work in progress. The goal: **say an animal out loud, and a low-cost SO-101 robot arm draws it**, without anyone recording drawing
demonstrations. (Until 24 December the plan was to start from a photo.)

[![the finished penguin on the page, and the arm above the iPad that shows it](docs/img/18_penguin.jpg)](docs/video/penguin_with_voice.mp4)

"I want you to draw a penguin." Blue is the drawing asked for, black is what the pencil drew. Videos with sound, from the sentence to the finished drawing: [the penguin](docs/video/penguin_with_voice.mp4)
(27 s) and [a tiger](docs/video/tiger_with_voice.mp4) (30 s). The drawing itself is shown 12 times faster.
All five filmed drawings in full quality, upright: [penguin, tiger, dog, platypus and shark](https://github.com/FelixW1020/so101-pet-portraits/releases/tag/videos).

[![eight animals drawn by the arm](docs/animals/all.png)](docs/animals)

Eight animals so far, each with its raw ink, the sketch asked for and pictures: [docs/animals](docs/animals).

![the arm draws a white fox on the iPad, sped up](docs/img/17_white_fox.gif)

Asked for by voice as well: "a white fox", 26 December, sped up about 20 times. Videos: [close-up](docs/video/white_fox_closeup.mp4) and [whole arm](docs/video/white_fox_timelapse.mp4) (9 times
faster), [full length](docs/video/white_fox_full_length.mp4) (4 min), [the first try](docs/video/white_fox_first_try_timelapse.mp4) before the correction, and
["a cat"](docs/video/cat_timelapse.mp4), where three lines left no ink.

**Status, 26 December 2026.**
- *Listening works:* Whisper runs on the Mac and understood 20 of 20 spoken requests.
- *A request becomes a drawing in about a second,* for 119 animals. It is looked up among 28,065 line drawings made for this project, because that beat the model trained to
  draw from scratch ([results](#can-it-draw-what-was-said)).
- *The arm draws what was said:* "a white fox", "a cat", "a tiger" and "a penguin" on 26 December, on a real iPad, the last two started with Send on the page. A new correction for the sticking joints brought the ink from 4.9 mm
  to 0.8 mm off its lines (RMS, the same fox before and after, one drawing each). Curves still have small steps, and round eyes come out square.

![the same fox before and after the correction](docs/img/16_fox_before_after.png)

Blue is what was asked for, red is what the iPad received. How it works: [arm/steady.py](arm/steady.py), with a [model of the joints](arm/joints_model.py) fitted to the arm's own drawings.

<img src="docs/img/11_first_dog_photo.jpg" width="640" alt="the SO-101 arm holding an Apple Pencil above an iPad that shows its boxy line drawing of a standing dog">

The arm and its first dog, two days earlier. Many curves became straight lines, because the arm's joints stick
([the drawing alone](docs/img/10_first_dog.png)). Before it came the circles:

![three attempts at a circle: two stopped early, the third finished](docs/img/09_first_circles.png)

Blue is the circle asked for, black is what the iPad received. What made the difference: stiffer motors, then drawing three
times faster. The whole evening, mistakes included, is at the end of the [notebook](NOTEBOOK.md).

![the page the iPad shows: a drawing square and six ArUco tags](docs/img/06_ipad_page.png)

## How it is meant to work

1. **Listening** ([speech/listen.py](speech/listen.py)): Whisper large-v3-turbo on the Mac. The sound never leaves it.
2. **Artist** ([speech/](speech)): a sentence goes in, at most 32 pen strokes come out. The drawings were made by FLUX.2 klein 4B and traced into strokes
   ([trace.py](speech/trace.py)). [library.py](speech/library.py) finds the one that fits the words best. For any other animal a flow-matching transformer
   (21M weights) trained on the same drawings makes a guess, usually a poor one.
3. **Finding the iPad** ([ipad/](ipad), [arm/ipad.py](arm/ipad.py)): the camera sees six ArUco tags on the screen, then the
   arm taps five points and the iPad reports where each tap landed.
4. **Drawing** ([arm/](arm)): the sketch is shown first, and the arm moves only after a click on Send ([live/](live)), or a typed "go" ([speech/talk.py](speech/talk.py)). The iPad
   records every stroke.
5. **Learning**: compare what was asked with what was drawn, and correct the next drawing. A JEPA world model
   ([model.py](model.py)) competes here with plain calibrations.

## Can it draw what was said?

A separate image model (CLIP) had to pick the animal out of ten names, for 216 requests per column that no method had seen. By chance it would be right 10 % of the time.

| Method | 108 trained animals | 12 animals never trained on |
|---|---|---|
| Trained artist, best of 8 | 84 % | 33 % |
| Looked-up drawing of the same animal | **92 %** | none to look up |
| New FLUX picture, traced, best of 4 | 90 % | **84 %** |
| Real drawings from the same source | 92 % | 93 % |

![random requests for trained and unseen animals, drawn by four methods](docs/img/14_final_test.png)

The trained artist passed the mark set beforehand (80 %), but lost to simply looking a drawing up, and it cannot draw an animal it never saw. So the lookup is used, now with the
twelve test animals added, except the leopard: its spots needed too many lines. A person has not judged the drawings yet. Training and pictures took one rented GPU for 7.5 hours, about $14.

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
| [live/](live) | The page on the Mac to use it all: say an animal, look at the drawing, press Send, and the arm draws it (Stop lifts the pencil). It shows the drawing as it grows and two cameras, and makes a video with your voice: `node live/server.js`, then http://localhost:8770. `node live/check.js FILM` tries it without the arm |
| [speech/](speech) | Speech to strokes: listening, training data, model, lookup, scoring, and the scripts for the rented GPU. The trained weights and the drawings are not in here |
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
python speech/test_library.py     # looking up a drawing by words
```

Commands that move the arm refuse to run without `--i-may-move-the-arm`. The limits in them were chosen for one particular
arm: check them before using them on yours.

The first look at the iPad also needs a rough camera calibration, `projects/hand_video/camera.json`, which is not public yet.

**Data:** the speech artist trains only on pictures from FLUX.2 klein 4B (Apache 2.0) and on Google's Quick, Draw! drawings (CC BY 4.0). The earlier experiments
used pet sketches from ControlSketch (SwiftSketch), which states no licence, so its data is not included here. The dog above is the arm's own drawing of one of those sketches.
