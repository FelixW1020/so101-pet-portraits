# Notes: planner, control and learning experiment

Files: `renderer_model.py` (control, oracle, two extra controls), `planner.py` (planner, JEPA wrapper,
JEPA update), `learn_sim.py` (pretend real arm, targets, metric, experiment, plot).

Distances are mm between lines (nearest point on the other line, both directions, averaged), from the
simulator's true pen path. This is smaller than the 2.24 mm in NOTEBOOK.md, which compares points at the
same moment along the stroke and so also counts sliding along the line.

## 23 Dec 2026

**How much room is there? (geometry only, no pictures; 64 random arms, 64 random strokes each)**

| commands planned with | median error | 10-90% of arms |
|---|---|---|
| nothing (open loop) | 1.47 mm | 0.82-2.26 |
| simulator with z = 0 (the average arm) | 1.42 mm | 0.78-2.20 |
| best plain calibration, fitted to the true pen path | 0.38 mm | 0.28-0.48 |
| true z | 0.21 mm | 0.19-0.23 |

Without an extra error, a plain calibration already gets 87% of what a perfect model gets. The rest,
0.17 mm, is a sixth of a pixel at size 112 (1.07 mm per pixel).

**Gradient descent or CEM?** Oracle with ripple 0.6 mm, 8 arms, 4 half-drawn pages, 5 strokes ahead,
noise-free line against its own target (160 strokes). A gradient step is counted as 2 model calls.

| planner | calls | median | 90% |
|---|---|---|---|
| none | 0 | 1.434 | 2.819 |
| Adam 10 / 20 / 30 / 60 steps | 20 / 40 / 60 / 120 | 0.278 / 0.144 / 0.109 / 0.087 | 0.953 / 0.362 / 0.240 / 0.182 |
| CEM | 64 / 288 / 960 | 0.698 / 0.447 / 0.362 | 2.089 / 1.679 / 1.210 |
| CEM 3 x 16, then Adam 15 | 78 | 0.166 | 0.362 |

Adam is used: 40 numbers per plan is too many for CEM. This was measured on drawn models with a
coarse-to-fine blur; the JEPA's embedding distance has no such blur, so repeat it on a trained
checkpoint (`--method cem` and `mix` are there).

**Failed:** the bending grid of the stronger calibration used `grid_sample`, whose gradient does not exist
on MPS. Written out by hand instead.

**Failed (misleading log):** the fit printed a loss that went up during fitting, only because the blur
gets sharper half-way. It now reports both ends at the same blur.

**Can the controls learn the arm from photos?** 8 arms, 112 px photos of drawn portraits, line error
against the noise-free line on new strokes. Median (worst arm), mm:

| model | no extra, 32 strokes | 320 strokes | ripple 0.6 mm, 32 | 320 |
|---|---|---|---|---|
| no model | 1.222 | | 1.272 | |
| plain calibration (12 numbers) | 0.347 (0.604) | 0.242 (0.475) | 0.506 (0.665) | 0.428 (0.601) |
| same, 3 times the fitting steps | 0.327 (0.663) | not run | 0.525 (0.696) | 0.423 (0.595) |
| + 6 x 6 bending grid + direction shift | 0.308 (0.435) | 0.269 (0.344) | 0.493 (0.627) | 0.449 (0.549) |
| + 12 x 12 grid instead | not run | not run | 0.462 (0.585) | 0.384 (0.490) |
| simulator equations, z fitted | 0.121 (0.271) | 0.060 (0.083) | 0.397 (0.512) | 0.378 (0.419) |

- The plain calibration is not under-fitted: more steps change nothing.
- z can be read from 112 px photos to 0.06 mm, so size 112 does not hide the backlash and the lag.
- With the ripple even a perfect z-fit stops at 0.38 mm. **Fitting only z cannot learn an error that is
  outside z.** Beating the control there needs the weight update.
- The 6 x 6 grid is wider than the ripple's waves, so the stronger control uses 12 x 12.

**Re-planning often does not help.** Oracle, ripple, 8 arms, 2 portraits: whole-page error 0.222 mm when
planning every 5 strokes (40 steps), 0.224 every 2, 0.215 every stroke (30 steps); open loop 1.225. An arm
that makes the same error on every stroke gives a new photo nothing to say that the last one did not. So
the photos help only through learning. The experiments plan every 5 strokes with 30 steps.

**Headroom on real sketches (geometry only, CPU).** 80 ControlSketch cats and dogs (every 5th of
`prep_catdog/strokes.npy`), 40 arms, 32 strokes each, calibrations fitted to the true noise-free line
of 320 strokes, so these are best cases for the controls. Median mm:

| extra error | open | plain calibration | stronger calibration | true z only | true z + extra | gap plain - ceiling (10-90% of arms) | gap stronger - ceiling |
|---|---|---|---|---|---|---|---|
| none | 1.125 | 0.430 | 0.388 | 0.231 | 0.231 | 0.199 (0.086-0.324) | 0.146 |
| ripple 0.3 mm | 1.137 | 0.462 | 0.396 | 0.286 | 0.232 | 0.223 (0.133-0.331) | 0.164 |
| ripple 0.6 mm | 1.186 | 0.537 | 0.422 | 0.402 | 0.242 | 0.293 (0.237-0.363) | 0.191 |
| ripple 1.0 mm | 1.215 | 0.665 | 0.508 | 0.591 | 0.261 | 0.415 (0.366-0.523) | 0.249 |
| click 0.6 mm | 1.151 | 0.480 | 0.396 | 0.417 | 0.233 | 0.254 (0.152-0.333) | 0.158 |

The size of the extra error is my choice and it decides how much a JEPA can win. It has to be measured
on the real arm before the simulated gap means anything there.

**JEPA path, checked with the untrained `runs/smoke/wm.pt` (shapes and gradients only).** Gradients of the
planner's cost with respect to commands and z agree with finite differences (double precision, 5 strokes
ahead). z update and per-arm weight update run; the shared weights stay untouched; all JEPA conditions run
through `learn_sim.py`.

**The z update works on a perfect JEPA.** Test only: a stand-in network whose embedding is the ink itself
and whose prediction is the simulator without noise, run through the same `JEPAModel.update`. After 32
strokes the line error fell from 1.775 to 0.157-0.169 mm, about the same for n_eff 4, 16 and 64. So if
the real JEPA fails to learn an arm, look at the network first, not at the update.

**Failed: out of memory at my own cap of 1.4 GB.** Three causes. (1) One `sim.ideal` call with 40 strokes makes
the MPS driver keep 1.1 GB for good, although 26 MB is in use; rendering in smaller chunks takes 36 MB.
(2) MPS queues work, so finished buffers pile up; the planner now waits once per step. (3) The JEPA is
planned 2 arms at a time at the default size.

**First full experiment: ripple 0.6 mm, default gear play** (`runs/learn/drawn_ripple`, plot inside). 8 arms,
2 seeds, 10 portraits of 32 strokes, 80 real sketches. Whole-page distance, median over arms (10-90%):

| condition | portrait 1 | portraits 6-10 |
|---|---|---|
| open loop | 0.929 | 0.864 (0.711-1.406) |
| plain calibration, refitted | 0.930 | 0.420 (0.379-0.556) |
| stronger calibration (12 x 12 grid) | 0.930 | 0.397 (0.349-0.525) |
| simulator equations, z fitted | 0.886 | 0.369 (0.341-0.447) |
| oracle without the ripple | 0.356 | 0.366 (0.334-0.438) |
| oracle | 0.245 | 0.248 (0.230-0.325) |

Control minus oracle: 0.169 mm, above 0 for 8 of 8 arms. The control learns all it can from ONE portrait
and is flat after that. A learning curve that improves over ten portraits needs something that is slow to
learn, and nothing here is. With each stroke held against its own target the gap is 0.205 mm.

**Two play numbers close the gap** (geometry only, CPU, 40 arms, 32 strokes each, 80 real sketches, controls
fitted to 320 noise-free strokes; plans now also refined on line distance, so numbers differ a little from
the first table). "+ play" is the textbook dead band: two fitted numbers, no lag. Median mm, and the
median gap to the ceiling:

| gear play | extra | open | plain | stronger | plain + play | + play + 12 x 12 grid | true z only | ceiling |
|---|---|---|---|---|---|---|---|---|
| default | none | 1.120 | 0.387 (gap 0.181) | 0.357 (0.147) | **0.221 (0.007)** | not run | = ceiling | 0.206 |
| default | ripple 0.6 | 1.134 | 0.483 (0.270) | 0.437 (0.212) | 0.406 (0.185) | 0.320 (0.111) | 0.396 (0.166) | 0.216 |
| default | ripple 1.0 | 1.223 | not run | not run | 0.583 (0.360) | 0.474 (0.257) | not run | 0.232 |
| default | click 0.6 | 1.149 | not run | not run | 0.296 (0.084) | 0.237 (0.028) | not run | 0.207 |
| **wide** | none | 1.288 | 0.640 (0.386) | 0.638 (0.374) | **0.247 (0.007)** | not run | = ceiling | 0.237 |
| **wide** | ripple 0.6 | 1.303 | 0.700 (0.449) | 0.657 (0.402) | 0.426 (0.179) | not run | 0.413 (0.164) | 0.241 |

Larger gear play does leave a plain calibration further behind (0.39 instead of 0.18 mm), but that room is
not the JEPA's: a calibration with two more numbers takes all of it. What z describes, 14 fitted numbers
describe as well. Only errors outside z are left, and those can be learned only by changing weights.

**JEPA `runs/pic16/wm.pt` (1,500 steps, default play). Fitting z from photos and commands.** 8 arms, 24 new
strokes per arm from held-out sketches. Offset score as in `train_wm.py`, median over arms:

| z | offset score | the same z put into the simulator is off by |
|---|---|---|
| true | 1.14 mm | 0 |
| 0 (average arm) | 1.76 | 0.78 mm |
| another arm's | 2.06 | 1.25 |
| fitted to 4 / 8 / 16 strokes | 1.13 / 1.27 / 1.15 | 0.64 / 0.47 / 0.42 |
| fitted to 32 / 64 / 128 strokes | 1.22 / 1.18 / 1.07 | 0.46 / 0.37 / 0.39 |

As commanded: 1.77 mm mean shift. So 4 strokes are enough to get all this network can give. But only some
of z is learned. Error of each fitted number after 128 strokes, where 1 means nothing was learned: rotation
0.17, offset 0.23, line width 0.47; scale 1.09, warp 1.03, press 1.24, backlash 1.29, lag 1.46. What it
gets right is what a plain calibration gets right.

**Planning through pic16 (told the true z).** 8 arms, 4 half-drawn pages, 160 strokes, noise-free line
against its own target:

| planner | calls | median | 90% | JEPA's own cost |
|---|---|---|---|---|
| commands = targets | 0 | 1.026 | 1.974 | 3.286 |
| the oracle's plan | - | 0.134 | 0.376 | 3.222 |
| Adam 15 / 30 / 60 | 30 / 60 / 120 | 0.886 / 1.000 / 1.070 | 1.625 / 1.701 / 1.903 | 2.977 / 2.933 / 2.927 |
| Adam 30, one stroke ahead | 60 | 0.874 | 1.642 | 2.988 |
| CEM 4 x 16 / 6 x 48 | 64 / 288 | 0.975 / 0.788 | 1.778 / 1.704 | 3.215 / 3.089 |
| CEM 6 x 48, one stroke ahead | 288 | 0.769 | 1.637 | 3.032 |
| CEM 3 x 16 + Adam 15 | 78 | 0.910 | 1.632 | 2.972 |

(Measured with the first goal picture, see below.) The model is the limit, not the planner. In 72-100% of plans the planner finds commands that the JEPA likes better than the
oracle's near-perfect ones, and more Adam steps make the cost lower and the drawing worse. CEM draws a
little better because it searches less hard for the network's mistakes.

**Failed: a better goal picture.** One stroke ahead the oracle's command cost 1.23, although 1 should mean "the
stroke is missing". I suspected my goal (a clean line painted into the photo) and tried eight combinations:
goal photographed 1, 4 or 16 times by the camera model, cost on all patches, touched patches, or touched
patches and neighbours. The cost became sensible (0.17-0.40), but the oracle's command still beat the
uncorrected one for only 54-65% of strokes, against 94-97% for one that is 3 mm off each way. Drawn error was
0.87-0.93 mm for the three variants tried in planning. The network sees 3 mm errors, not 1 mm ones. The 4-photo goal is kept because its cost
can be read, not because it draws better.

**Speed.** With a training run on the GPU the JEPA planner needs 2.3 s per step on MPS and 0.35 s on the
CPU, so use `--device cpu` for small checkpoints.

**Stopped early (23 Dec, 19:22): the real arm was in use and the Mac had to be quiet.** INCOMPLETE:
- Strength of the prior in the z-fit, pic16, 32 strokes: n_eff 2 gave offset score 1.14 mm, 16 gave 1.22, 128
  gave 1.26. With 128, z drifted further from the truth than z = 0 (0.97 against 0.82). Three settings, one
  seed: no reason to change the default yet.
- Never ran: 600 fitting steps on 128 strokes; the plain calibration on the same strokes and in the same
  offset score as pic16. So there is no like-for-like offset number for a calibration.
- Never ran: any portrait drawn by a trained JEPA in the full loop (open, frozen, refitted, weights updated).
  The planning numbers above are single plans with the TRUE z. Whether a JEPA improves from its own strokes
  is untested. The weight update has only been checked for shapes on the untrained checkpoint.
- Never ran: the closed loop with no extra error and with ARM_PLAY=wide; `PlayRenderer` fitted from photos
  (its numbers are geometry only, fitted to the true noise-free line).
- After stopping: fixed a crash of the calibration fit with 5 or fewer steps (log only; all runs used 200). All conditions pass a two-stroke check.

**To continue** (heavy; not while the arm is in use):

    ARM_PLAY=wide python learn_sim.py --out runs/learn/wide16 --ckpt runs/wide16/wm.pt --device cpu --extra ripple \
        --targets data/controlsketch/prep_catdog/strokes.npy --start 300 --every 1 --steps 20 \
        --conditions open renderer play oracle frozen jepa jepa_ft jepa_true

Drawings 300-399, the only ones the JEPA has not trained on, are all dogs.

## 23 Dec 2026, evening: `runs/wide16/wm.pt` (6,000 steps, ARM_PLAY=wide)

All of this uses ARM_PLAY=wide, also for the pretend arm. `pic16` is dropped.

**Step 1, how much is left for the JEPA?** See the two "wide" rows of the table above. Without an extra error:
plain calibration 0.640 mm, stronger 0.638, plain + two play numbers 0.247, true z 0.237. So 0.386 mm is
left above a plain calibration and 0.007 mm above calibration + play.

**Step 2, fitting z through the JEPA from photos and commands alone.** 8 unseen arms; 10 portraits of held-out
sketches drawn open loop; N strokes taken at random from those 320; tested on 32 strokes per arm of an 11th
sketch. The calibrations got the same photos and the same number of steps. One score for all: their expected
page goes through the JEPA's encoder and then through the offset score of `train_wm.py` (the 81 shifted pages
are cached; the cached score differs from the original by under 0.001 mm). Median over arms (range), mm:

| strokes | JEPA, z fitted | plain calibration | calibration + play |
|---|---|---|---|
| 0 | 1.75 (1.45-3.99) | 2.00 (as commanded) | 2.00 (as commanded) |
| 8 | 1.19 (0.77-1.80) | 1.04 (0.77-1.43) | 0.43 (0.31-0.49) |
| 32 | 1.00 (0.73-1.05) | 0.86 (0.75-1.23) | 0.31 (0.26-0.47) |
| 96 | 0.95 (0.70-1.13) | 0.96 (0.57-1.44) | 0.33 (0.25-0.44) |
| 320 | 0.88 (0.75-1.03) | 0.97 (0.45-1.35) | 0.33 (0.21-0.36) |

JEPA told the true z: 0.95 (0.61-0.99); another arm's z: 2.57. The simulator with the true z and no noise: 0.29.
So the z-fit works and by ~96 strokes is as good as the true z. After that the network's own precision is the
limit. It ties with a plain calibration and is 2.7 times worse than calibration + play after 320 strokes.
Error of fitted z after 320 strokes (1 = nothing learned): rotation 0.14, offset 0.22, scale 0.24, width 0.43,
backlash 0.44, press 0.89, warp 1.24, lag 1.93. Unlike pic16 it now learns some of the backlash. But it hardly
uses it: true z with only the backlash set to average scores 1.00 instead of 0.95.

**Planner on wide16** (true z, 8 arms, 160 strokes, noise-free line against its own target): commands = targets
1.179 mm, oracle's plan 0.214, Adam 15 / 30 steps 0.732 / 0.714, Adam 30 one stroke ahead 0.659, CEM 6 x 48
0.784, one stroke ahead 0.639. The oracle's command now beats the uncorrected one for 77% of strokes (pic16:
59%), but the JEPA still likes its own plans better than the oracle's in 100% of Adam plans. Kept the same
planner for every condition: Adam, 5 ahead, 30 steps.

**Weight update, checked before the experiment** (4 of these arms, ripple 0.6 mm; learning rate judged by photo
loss on 32 strokes that were not used; the experiment uses other arms):

| | offset score | held-out photo loss |
|---|---|---|
| 32 strokes: z only | 1.10 | 0.1284 |
| 32 strokes: + weights, 3e-5 / 1e-4 / 3e-4 / 1e-3 | 1.09 / 1.09 / 1.09 / 1.21 | 0.1307 / 0.1376 / 0.1389 / 0.1549 |
| 288 strokes: z only | 0.85 | 0.1146 |
| 288 strokes: + weights, same rates | 0.84 / 0.81 / 0.88 / 1.09 | 0.1096 / 0.1108 / 0.1144 / 0.1321 |
| 288 strokes: plain calibration / + play | 0.90 / 0.55 | |

3e-5 (the value set before any trained network existed) had the lowest held-out loss and is kept. With one
portrait the weight update makes the held-out loss worse; with nine it helps by 4%.

**Step 3, ten portraits with the JEPA** (`runs/learn/wide16_ripple`). SMALL: 4 arms (none of those above), 1 seed,
held-out sketches, ripple 0.6 mm, same targets and noise for all. Whole-page distance, median over arms
(10-90%), mm:

| condition | portrait 1 | portraits 6-10 |
|---|---|---|
| open loop | 1.216 | 1.192 (1.093-1.635) |
| JEPA frozen (z = 0) | 1.134 | 1.032 (0.990-1.468) |
| JEPA told the true z | 0.677 | 0.620 (0.604-0.675) |
| JEPA, z refitted | 1.134 | 0.614 (0.595-0.656) |
| JEPA, z + weights | 1.134 | 0.596 (0.572-0.641) |
| plain calibration | 1.214 | 0.603 (0.548-0.696) |
| stronger calibration | 1.214 | 0.584 (0.519-0.652) |
| calibration + play | 1.146 | 0.399 (0.368-0.428) |
| oracle | 0.316 | 0.301 (0.286-0.311) |

- True: the drawings improve because the world model learned from its own strokes (refitted beats frozen on 4 of
  4 arms, by 0.40 mm).
- Not true: that this is more than a calibration fix. The JEPA ties with a plain calibration (2 of 4 arms each
  way) and loses to calibration + play on 4 of 4 arms.
- All of the learning happens after portrait 1. Nothing improves from portrait 3 to 10 in any condition.
- Held stroke by stroke against its own target the JEPA is slightly behind: 0.902 (z) and 0.868 (z + weights)
  against 0.803 for the plain calibration.

**Mistake found: medians were slightly low.** `torch.median` gives the lower of the two middle values when their
number is even. `learn_sim.py` now uses a true median, and the ripple and step 3 tables above were recomputed.
The step 2 table was rerun. The geometry tables (40 arms), the weight-update table (4 arms) and the tests before
the evening still have the lower middle value; it applies to every row of a table alike.

**Step 3 again with four more arms** (`runs/learn/wide16_ripple_b`, arm seed 556, other targets and noise; five
conditions). Pooled, 8 arms, 1 seed each (`runs/learn/wide16_ripple_8arms`, plot inside), median (10-90%), mm:

| condition | portrait 1 | portraits 2-5 | portraits 6-10 | 6-10, each stroke against its own target |
|---|---|---|---|---|
| open loop | 1.018 | 1.093 | 1.101 (0.645-1.459) | 1.684 |
| JEPA, z refitted | 0.985 | 0.629 | 0.604 (0.504-0.643) | 0.900 |
| plain calibration | 1.017 | 0.581 | 0.525 (0.439-0.650) | 0.684 |
| calibration + play | 0.985 | 0.388 | 0.382 (0.366-0.428) | 0.481 |
| oracle | 0.285 | 0.274 | 0.275 (0.241-0.308) | 0.354 |

**The JEPA loses.** To the plain calibration on 6 of 8 arms (median 0.07 mm; stroke by stroke 7 of 8 arms, 0.17 mm),
to calibration + play on 8 of 8 (0.23 mm; stroke by stroke 0.37 mm). The first four arms alone looked like a tie.
On the four new arms, which start with a small error (open loop 0.72 mm), the JEPA gains little over open loop:
its own imprecision is about as large as the error it should remove.

What would have to be true for the claim to hold: (1) the network must place a line to about 0.3 mm, not 0.8-0.9;
(2) the real arm must have an error that calibration + play + a bending grid cannot describe. With this ripple that
leaves 0.11 mm in the default-play geometry table. Both can be measured before any more JEPA training: draw a few
sheets with the real arm, fit the three calibrations, look at what is left.

**Not tuned to win.** Same planner, steps and photos for all. Changed for the JEPA: the 4-photo goal (no measured
gain) and running it on the CPU. Chosen on other arms: nothing; the 3e-5 learning rate was only confirmed.

**Problems found in `sim.py`, `model.py`, `train_wm.py`** (not edited):
- `train_wm.py` holds out sketches 300-399. All 100 are dogs; all 200 cats are in the training set. So nothing
  here tests the JEPA on an unseen cat.
- `as_commanded_offset` is the mean shift of the points, not the embedding score the JEPA gets. On the same strokes
  the first reads 2.23 mm and the second 2.00, so the JEPA's lead is slightly overstated.
- With `picture=True`, `predict` draws the stroke with many small operations: 2.1 s per planner step on MPS, 0.27 s
  on the CPU. `sim.ideal` with 40 strokes in one call makes MPS keep 1.1 GB; `chunk=3` in `sim.render` avoids it.

**Scripts.** `checks/headroom.py` (step 1), `checks/fit_z.py cpu` (step 2), `checks/weight_update.py cpu`,
`checks/jepa_planner.py CKPT plan`. Set ARM_PLAY=wide for wide16.

**Not done.** Several seeds per arm with the JEPA; JEPA conditions without the ripple; `jepa_ft`, `frozen` and
`jepa_true` on the second four arms; the calibration with play AND grid as a condition in the photo experiment.
