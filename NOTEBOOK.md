# Notebook: pet portraits

Every approach tried, including the ones that failed, and what replaced them.

## Where things stand (23 Dec 2026)
- Simulator works (`sim.py`).
- **Changed to a brush pen (Felix, 23 Dec).** With a marker the JEPA was not needed: a 14-number calibration
  was as good as a perfect model in simulation. Now: calibration for the arm, JEPA for the brush.
- **Next is the real brush, before any training.** `gate.py` decides from real strokes whether a formula
  is enough (96 strokes, each different one painted twice). The arm agent is adding pressure control and the session (dry run only).
- Artist code works in a smoke test (`docs/notes_artist.md`); not trained for real.
- Arm code written and dry-run only (`arm/`, `docs/notes_arm.md`). The arm has not moved.
- Planner, controls and learning test written (`docs/notes_planner.md`).
- Not started: anything on the real arm, any GPU rental, any GitHub repo. Each needs Felix's go-ahead.

**Two sessions work here since 23 Dec, 19:08.** Session 59029d: arm/, brush.py, gate.py, sim.py, model.py,
train_wm.py, this file and the plan. Session a7eccb: artist/, learn_sim.py, planner.py, renderer_model.py,
docs/notes_planner.md, runs/show. Commit with explicit paths. Neither moves the arm without Felix's go-ahead.

## 23 Dec 2026

**Simulator.** 18 hidden numbers describe how an arm goes wrong (offset, rotation, scale, warp,
backlash, lag, line width, pressure). A random arm misses by 2.24 mm (median; 90% under 4.10 mm).
The random part that no model can learn is 0.29 mm. Speed on the M3 Pro: 869 strokes/s at 112 px,
294/s at 224 px. Picture: `docs/img/01_simulator.png` (top: commanded, bottom: photo of the result).

![simulator](docs/img/01_simulator.png)

**First JEPA test looked like a failure and was only too short.** 8.0M parameters, 100 steps: the
predicted page was no better than "nothing changes", at over 2 s per step on a Mac short of memory.
A small model on 32 fixed sheets showed why: embeddings collapse to almost zero for the first ~200
steps, then SIGReg pulls them apart and the prediction error falls to 0.23 of the "nothing changes"
error on changed patches by step 560 (50 s). Those are training pages, so it shows that the setup
can learn, not that it generalises.

**Brev** is logged out on the Mac (`brev ls` waits for a login answer for ever). Listed prices that
day: A6000 48 GB $0.60/h, A100 80 GB $1.68/h.

**First real JEPA run failed (`runs/mac_small`, stopped at step ~2,000 of 5,000).** 1.6M parameters,
patch ViT encoder, SIGReg over random patches. On arms never trained on, at step 2,000 the predicted
line was 4.35 mm (median) from the drawn one; assuming the arm draws what it is told gives 1.24 mm.
Giving it the wrong arm's numbers made no difference (4.29 mm), so it ignored them. Reading the
*true* next page back out of its embedding was already 2.47 mm off: the encoder drops fine position.
(This metric is the shortest distance between lines, so it reads lower than the 2.24 mm above,
which compares matching points along the stroke.)

My explanation, not yet tested: most patches are blank paper, and forcing blank patches to look
Gaussian makes the encoder fill them with other things instead of describing ink. Change under test:
an encoder that sees about 16 px around each patch and is not told where the patch is, with SIGReg
only on patches that contain ink. A 40-second comparison said nothing (118 and 58 steps, the GPU is
shared with the agents), so it was replaced by a 1,500-step run.

**Practice strokes were too gentle.** Found by the artist agent, checked again by me on 400 cat and
dog sketches: 92% of real strokes have a control-point corner over 69 degrees (median 153), and
`sim.random_strokes` never makes one (median 48). To do: mix real sketch strokes into training.
Some real strokes also have control points outside the page (-0.21 to 1.28).

**New encoder: works better.** Same step (1,500), arms never trained on: 2.07 mm against 5.22 mm for
the first encoder, and the wrong arm's numbers now hurt (2.80 mm), so it uses them. Baseline 1.24 mm.

**New score.** The decoder read even the true page 2.5 mm off, which hid the JEPA's quality. The
offset score shifts the true line on a grid and asks which shift looks most like the prediction in
embedding space. True page: about 0.1-0.5 mm. "As commanded": about 2.2-2.5 mm depending on the test
strokes. Half the practice strokes now come from 300 real sketches; 100 are held out for testing.

**Arm code, dry run (agent; I checked the lock and the sheet).** All six commands that use the arm or
the camera refuse without their flag. My first two checks of this were worthless (missing argument,
then zsh passing the command as one word). Findings that change the plan:
- The pen cannot stand straight up at the page: 67 degrees with 9 cm of marker, 75 with 6 cm.
- The scene camera at 38 degrees merges lines 1 mm apart; it must look down at 60 or steeper.
- Gear play fitted from old recordings is larger than the simulator's 1.0 +- 0.5 mm: roughly 1-4 mm in
  x and 1-10 mm in y. The simulator's ranges must be widened before the final training run.
- The load stop is weak (16 mm of push in the pretend arm), so the floor on descents is the protection.

**Embedding size 16, 32 or 64: undecided.** After 1,000 steps the offset scores were 3.19, 3.85 and
3.43 mm, all worse than "as commanded" (2.20). Under-trained, so no ranking. 16 kept: cheapest, and
no worse here.

**Showing the predictor the commanded stroke as a picture: the change that made it work.** Size 16,
unseen arms, half random and half held-out sketch strokes (offset score, median):

| step | JEPA | JEPA, wrong arm's numbers | as commanded |
|---|---|---|---|
| 500 | 2.23 | 2.60 | 2.20 |
| 1,000 | 1.24 | 2.73 | 2.20 |
| 1,500 | 1.20 | 2.49 | 2.20 |

On the held-out sketch strokes alone: 1.17 against 2.28 mm. The score itself reads the true page at
0.34 mm. The older decoder score still disagrees (3.21 mm at step 1,500, rising), so the decoder's
reading of predicted pages is not usable yet. One seed, 128 test strokes.

**Little room above a plain calibration (planner agent, still working, `docs/notes_planner.md`).** Real
sketches, 40 simulated arms: open loop 1.13 mm, 12-number calibration 0.43, perfect knowledge 0.23.
The JEPA can win about 0.2 mm, or 0.2-0.4 with an extra error a calibration cannot describe. The size
of that extra error was chosen by us, so the real arm has to be measured before renting a GPU for the
JEPA.
(I first wrote here that larger gear play would leave more room. Wrong: two fitted play numbers take it all.)

**Longer run with gear play as large as the old recordings suggest (`runs/wide16`, 6,000 steps, 54 min
on the Mac).** Unseen arms, offset score, median mm:

| step | JEPA | on held-out sketch strokes | JEPA, wrong arm's numbers | as commanded |
|---|---|---|---|---|
| 1,500 | 1.29 | 1.23 | 2.73 | 2.47 |
| 3,000 | 0.97 | 0.94 | 2.60 | 2.47 |
| 4,500 | 0.79 | 0.82 | 2.72 | 2.47 |
| 6,000 | 0.78 | 0.76 | 2.64 | 2.47 |

The score reads the true page at 0.21 mm. The decoder score now agrees in direction (1.17 against
1.34 mm). The last 1,500 steps gained almost nothing, but the learning rate was near its end by then,
so this does not show the model's limit. One seed, 128 test strokes.

**The controls learn, and leave little (planner agent, 8 simulated arms, 10 portraits, default gear play,
0.6 mm extra ripple).** Whole-page error over portraits 6-10, median mm: open loop 0.87, plain
calibration 0.42, stronger calibration 0.40, perfect knowledge 0.25. The JEPA has to land between
0.38 and 0.24 to be worth anything there. Not yet run with the larger gear play, and the JEPA itself
is not in this comparison yet.

**Longer JEPA run with large gear play (`runs/wide16`, 6,000 steps, 54 min on the Mac).** Unseen arms, true
arm numbers given, offset score, one seed, 128 strokes:

| step | JEPA | wrong arm's numbers | as commanded |
|---|---|---|---|
| 1,500 | 1.29 | 2.73 | 2.48 |
| 3,000 | 0.97 | 2.60 | 2.48 |
| 4,500 | 0.79 | 2.72 | 2.48 |
| 6,000 | 0.78 | 2.64 | 2.48 |

The JEPA itself works. Not yet planned with; the planner agent's tests used the weaker `pic16`.

**Why the claim fails in simulation.** Details and tables in `docs/notes_planner.md`.
- A plain 12-number calibration plus two gear-play numbers ends 0.007 mm from the ceiling, with default
  and with large gear play. In hindsight this had to happen: I built the simulated arm from a short
  formula, so a short formula describes it. I should have seen that before training anything.
- The calibration learns all it can from the first portrait. There is no ten-portrait learning curve.
- Planning through `pic16`, told the true arm: 0.77-0.89 mm at best, from 1.03 uncorrected. A refitted
  plain calibration reaches about 0.4 (another test setup, so only a rough comparison).
- Only errors that no short formula describes leave room (0.18 mm for a made-up ripple of 0.6 mm).
  Whether the real arm has such errors is unknown.

A marker line is easy to describe with a formula, so a world model has little to add. A brush is not:
the mark depends on pressure, speed, direction, how the bristles were left by the last stroke, and how
much ink remains. Proposed to Felix: calibration for the arm, JEPA for the brush. Not decided.

**Mistake: the held-out sketches were all dogs.** The file is sorted, so drawings 300-399 are dogs, and every
cat was trained on (200 cats, 100 dogs). So "held-out sketch strokes" above means dog strokes only. Strokes
are turned, scaled and flipped before use, so I expect little effect, but it was not measured. Now every
4th drawing is held out (50 cats, 50 dogs). `pic16` and `wide16` saw some of the new test drawings, so do
not score them on the new split; retrain first. Found by the planner agent.

**Closed loop through photos, 10 portraits in a row** (`docs/img/02_error_by_portrait.png`; 8 simulated arms,
2 seeds, 0.6 mm ripple). Portraits 6-10: open loop 0.87 mm, refitted renderer 0.42, stronger calibration
0.40, oracle 0.25. All learning happens in portrait 1.

*Corrected 23 Dec, 20:35:* these were 0.85 / 0.41 / 0.38 / 0.24. `torch.median` returns the lower of the two
middle values when their number is even, which matters with 4 or 8 arms. The plot still shows the old values.

**A trained JEPA in the same loop (`wide16`, large gear play, 0.6 mm ripple, 4 arms, 1 seed; run by the second
session).** Portraits 6-10, true medians: JEPA 0.614 mm, plain calibration 0.603, calibration + play 0.399,
perfect knowledge 0.301. The JEPA ties with the plain calibration and loses to two extra numbers for play. A
second seed is running.

![error by portrait](docs/img/02_error_by_portrait.png)

The 0.007 mm result is partly circular: the control's play term is the simulator's own equation.

**Brush pen: the decision script comes first (`gate.py`, `brush.py`).** It fits a strong formula (arm
calibration, gear play, width by pressure and direction, trailing, fading) to real strokes and compares its
error on unseen strokes with pure chance. Tested on two practice brushes: one that the formula can describe
and one with memory (bent and splayed bristles, ink running down). They test the script and say nothing
about a real brush. Four versions:

| version | formula brush, should be NO | memory brush, should be GO | what was wrong |
|---|---|---|---|
| 1 | 1.16 x chance | 1.18 x | camera grain on bare paper counted as ink |
| 2 | 2.59 x | 2.14 x | chance measured on thin strokes, error on heavy ones; formula lacked a y^2 bending term; repeats lined up, predictions not |
| 3 | 0.98, 0.88 x | 1.57, 1.52 x | tells them apart, but the line at 2 x was too strict |
| 4 | 4 of 4 right (0.90-1.24 x) | 2 of 4 right (1.04-1.79 x) | line at 1.25 x; new seeds overlap, two real memories missed |
| 5 | 4 of 6 right, 2 unclear | 3 of 6 right, 2 unclear, 1 wrong | new measure, see below; 48 strokes are too few |

Version 5 asks how much of the formula's error could be learned: where both copies of a stroke miss the
formula's prediction in the same way it is systematic, where they differ it is chance. Below 17% the formula
is enough, above 25% go on, between is unclear. Limits set on seeds 10-13 (1-16% against 27-45%), then checked
on seeds 14-19 without changing them (the row above).

**96 strokes, same limits, seeds 20-25: 9 of 12 right, 2 unclear, 1 wrong.** Formula brush 5 of 6 right (1-16%,
one at 26% called "go on"). Memory brush 4 of 6 right (34-44%), two unclear (20%, 23%), none dismissed. The first
real brush session therefore has 96 strokes. Tuning stops here: these brushes are made up, and the real one
will say more. The rule is not certain: expect about one wrong answer in ten and a few "paint more".

Version 3 draws every stroke twice in the order A B A B: both B's follow the same stroke, so they differ only
by chance; the A's follow different strokes, so they also show memory.

Also fixed: `sim.render` crashed unless the number of points minus one was a multiple of `chunk`. Earlier runs
used sizes that fit; output for those is identical.

## Not yet verified
- That the simulator's errors resemble the real arm's.
- That 32 strokes per portrait are enough to learn from.
