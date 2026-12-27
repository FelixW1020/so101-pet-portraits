# Notebook: pet portraits

Every approach tried, including the ones that failed, and what replaced them.

## Where things stand (25 Dec 2026)
- **New goal: say an animal, and the arm draws it.** Everything up to the arm works: a spoken or typed request becomes a drawing in about a second. The arm has not drawn one of these yet.
- **The trained artist lost to looking up a finished drawing** (right animal 84 % against 92 %), so the lookup is what `talk.py` uses. For animals outside the list of 120 there is no good
  answer yet. Last entry, "The final test".
- **The real arm drew its first whole dog on the real iPad:** 32 strokes, 4 minutes, no stop. Recognisable but boxy: 2.3 mm off the
  nearest wanted line (median), 5.9 mm at worst. Before it one circle, 3.4 mm off (median). Details: last entry.
- **What limits it is the arm, not the stylus.** The base motor sticks and turns curves into straight lines and steps. Stiffening the base did not cure it (dogs two and three).
- The list below is from 23 Dec; where it says nothing has run on the real arm, that is no longer so.

### As of 23 Dec
- **Drawing on the iPad first (Felix, 23 Dec, late evening).** Paper, brush and printing are on hold. Page, tag finding and
  arm code are written and pass in simulation; nothing has run on the real iPad, camera or arm. Next: `arm/SESSION_IPAD.md`.
  On glass there is no ink, so the brush-memory question does not arise there: see the iPad entry below.
- Simulator works (`sim.py`).
- **Changed to a brush pen (Felix, 23 Dec).** With a marker the JEPA was not needed: a 14-number calibration
  was as good as a perfect model in simulation. Now: calibration for the arm, JEPA for the brush.
- **On hold: the paper session** (`arm/SESSION.md`): marker, then 96 brush strokes. `memory_test.py` decides from
  the real strokes whether the brush remembers earlier ones, which is what a JEPA would be for. `gate.py` failed: do not use.
- Arm code (`arm/`, `docs/notes_arm.md`) is ready and dry-run only. Reviewed three times by the second session, nothing
  open at 35e685d. After a stop with a bad reading it may say the pen is still on the paper when it is up: left so on purpose.
- Artist code works in a smoke test (`docs/notes_artist.md`); not trained for real. Needed whatever the brush test says.
- Waiting for Felix: brush pen and printed sheets; yes or no to a GPU for the artist; whether `artist/pressure.py` is wanted.
- Planner, controls and learning test written (`docs/notes_planner.md`).
- Not started: anything on the real arm, any GPU rental. Each needs Felix's go-ahead.

**Two sessions work here since 23 Dec, 19:08.** Session 59029d: arm/, brush.py, gate.py, memory_test.py, sim.py, model.py,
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

**Final marker result (second session; `wide16`, large gear play, 0.6 mm ripple, 8 arms, 1 seed each).**
Portraits 6-10, mm: open loop 1.10, JEPA 0.60, plain calibration 0.53, calibration + 2 play numbers 0.38,
perfect knowledge 0.28. The JEPA is worse than the plain calibration on 6 of 8 arms and worse than calibration
+ play on 8 of 8. An earlier note here said they tie; that was 4 arms.

![final marker result](docs/img/04_marker_final.png)

**Brush pressure on the arm (agent, dry run; `docs/notes_arm.md`).** On a pretend arm the brush height is
0.67-0.73 mm off, 0.41-0.60 mm when steered by the joint readings (new, never run on the real arm). That is
3-4 pressure levels in a 3 mm press. Suggested later: 5 mm press, 12 mm or more of soft bristle.

**Flaw in `gate.py` found by the arm agent.** Arm height errors repeat in both copies of a stroke, so they passed
for something the brush does: a brush without memory scored 0.40 and 0.52, a wrong "go on".
- Now it reads `measured` (where the joints say the brush went), not the command.
- *Failed:* fitting one height offset per pair of copies. It makes the two leftovers opposites, so a brush with
  memory scored -0.06 instead of 0.21.
- Now: what looks like a small arm error (sideways, along, deeper, deeper at one end) is removed from each copy
  on its own before the two are compared.
- *Failed:* on the real session's strokes with hidden arm height errors (4 seeds each), the brush without memory
  scores 0.02-0.22 and the one with memory 0.07-0.31. They overlap, so no limit works. The 9 of 12 reported
  earlier was for an arm with no height errors and does not carry over. `gate.py` must not be used to decide.

**Direct test of memory (`memory_test.py`).** The same stroke after a light and after a heavy one; no formula needed.
- *First version failed:* 12 different test strokes, 2 blocks each. "Remembers" for 0 of 20 brushes without memory
  and 1 of 20 with it. Only a memory 4 times stronger than my guess showed, in 3 of 8.
- *Why:* most of the difference between two copies came from the photo and from where on the page the arm painted,
  not from the brush.
- *Now:* two test strokes, 24 times each, always after the same light or heavy stroke, on the same spots in pairs of
  sheets; 8 camera frames averaged (was 5). Seeds never used before: 0 of 20 without memory, 18 of 20 with, 11 of 12
  with half the splay. Through the pretend arm with its height errors: 0 of 24 and 19 of 24.
- *Half a session (48 strokes) cannot work:* with 3 pairs per stroke p cannot get below 0.06. I had hoped to halve it.
- Rule: p < 0.05 and at least 0.15 mm of line width -> JEPA. Under 0.15 mm -> no. Else paint once more. The second
  round (192 strokes, p < 0.025) has not been checked on made-up brushes.
- The made-up memory is a guess. Only the real brush can tell.

**Review of the arm code by the second session:** 5 faults to fix before anything moves, 6 smaller. All fixed or
answered and in `check.py faults`; list in docs/notes_arm.md. Worst: one wrong sensor reading threw the arm.
Second round: the five hold (60 of 60 random Ctrl+C lifted the pen). Three smaller ones found and fixed.

**Checks of mine that proved nothing:** `check.py --rig` and `--brush` do not exist, and the script ignored them and
exited with success. Unknown options now fail. The right ones: 18 of 18 and 8 of 8 pass.

## Not yet verified
- Anything about the real arm or a real brush: every number so far is from simulation or old recordings.
- Steering the brush height by the joint readings.
- That the simulator's errors resemble the real arm's.
- That 32 strokes per portrait are enough to learn from.

**iPad instead of paper (late evening).** `ipad/` serves a page with a 120 mm square, six ArUco tags in the side margins and
every pen move logged. `arm/ipad.py` stands in for the camera: it returns the page as an image and the exact strokes.

![page](docs/img/06_ipad_page.png)

*Finding the iPad.* First from its tags and the hand-video project's old camera calibration, then exactly by five taps the
iPad itself reports. The taps also pair the camera with the arm, so afterwards the tags alone find a pushed iPad: within
0.2 mm on made-up pictures. The rough step looks as good there (0.2 mm) only because the made-up camera never moved.

*What failed first.*
- Saved glass height was 7 mm wrong: touches counted from the glass, the plane from the table. Found because strokes were refused.
- The place my search liked (28 cm out, 62.5 deg) ran out of reach once the simulated elbow hung loose. The search
  only counted a 2 cm sag. A scan with the sag included gave 26.5 cm and 60 deg: at least 20 deg of joint margin.
  **The paper placement in `setup.json` (26 cm, 67.5 deg) fails the same scan at paper height too, in 5 of 6 loose-elbow
  cases. 26.5 cm and 60 deg passes there as well (20 deg or more): `page.py --search` must count the sag before paper is used.**
- A press of 0.2 cm left 3 of 16 strokes broken on the likely arm; 0.3 cm left none.
- My check first joined strokes by order, so one broken stroke shifted all the rest and read as 36 mm off.
- For a loose elbow I relaxed the check: up to 3 of 16 strokes may break there. That is a known weakness, not a pass.

*Simulated dog* (left wanted, right drawn; top the likely arm, bottom a loose elbow): 32 strokes, 4.9 min, line off by
0.77 mm (likely arm, none broken) and 1.09 mm (loose elbow, 5 broken). The sketch comes from ControlSketch, not from our
artist, which is still untrained. Its licence is not stated: do not publish it.

*(The picture is not in the public repository, because it shows a ControlSketch sketch.)*

*What the iPad cannot answer.* A drawn line there has no ink and no memory, so there is nothing for a brush JEPA to learn.
What is left to learn is the arm, where the plain calibration beat the JEPA in simulation (0.53 against 0.60 mm). What it
gives: exact real strokes by the hundred, with no paper to change, so that comparison can be run on the real arm.

**Review of the iPad code by the second session: eight findings, all fixed the same night** (simulation only).
- *The arm went on pressing when the iPad locked* after the first tap (7.2 mm past the glass before the load stop). Now the page
  must have asked for news within the last second, or the arm stops and lifts: at most 2.5 mm deep in the new checks.
- *Strokes over 64 KB vanished without a word* (`keepalive` has that limit). Strokes now queue and are sent again until the
  Mac has them, once each: tested with 4,000 points and three failed posts.
- *An iPad that slid during the taps was accepted.* A tighter limit on the fit would also punish the arm's own errors, which
  nobody has measured on glass. Instead the arm taps the first point again at the end; over 2 mm beside it means a slide.
- Taps reported twice are ignored, a finger on the glass stops the run at once, the button must be gone, the last touches count
  for three hours, and `touch` refuses the wrong surface.
- *A moved camera* bends the page by 2.4 mm when tilted 2 deg or moved back 3 cm, and is refused. Moved 4 deg round the iPad it
  bends by only 0.2 mm: **that goes unnoticed.**
- *Found on the way:* `ipad.ink()` drew lines 17% too wide, because OpenCV makes lines 1.4 to 2.4 px thicker than asked. Fixed.
  `photo.draw_lines` has the same habit; it only draws test sheets, so its line widths there are about 1.2 mm, not 1.0.
- 12 fault cases are in `check.py ipad faults`.

**Second review: my fix had made a new fault** (simulation only, fixed). `forget()` ran after the arm had travelled to a point,
so a touch on the way was thrown away and the arm went on pressing, up to 9.7 mm. My pretend arm hung by the same angle
everywhere and could not show it. The second session found it by letting the hang grow with reach, and showed from the old
recordings (`hv_base`, `hv_pilot_base`) that this arm probably does that: elbow 0.5 deg near, 3.5 deg far.
- *Cause of three findings at once:* I compared goal heights between points, though the hang differs. Now everything is
  compared as the encoders see it: where the next touch is expected, the limit under the last tap, the check at the end.
- Loose gears change sides when the arm turns round, so the hang while hovering was not the hang on the way down. The pen now
  comes to each hover point from above and goes down at 1 cm/s at most, until the encoders see it 3 mm above the last tap.
- Taps now go at most 1.2 mm deep on every simulated arm that nothing is wrong with, and none of those is refused. The exception
  is an arm that hangs much more than recorded (5 to 6 deg at the far edge): it may be told that the far edge is out of reach.
- A pause in the network of up to 5 s at a tap, 20 s between strokes, is waited out. If the page changes size, everything stops.

**Strokes on glass are now steered by the encoders** (as the brush strokes were), press 2 mm instead of 3. Normal arm, hang as
recorded: line off by 0.24 mm instead of 0.99, deepest 3.5 mm instead of 6.5, no stroke broken or stopped (5 of 16 were stopped before).

*Two cautions.* The pretend arm's encoders see every error there is; real ones cannot see the brackets or the pen bend, so the
real line will be worse. And 0.24 mm leaves even less for a learned model of the arm than the calibration did: if the real arm
comes near it, JEPA has nothing to add to line drawing.

*Known weakness.* With a loose elbow 3 to 5 of 16 strokes still break where the elbow changes direction. I changed the check to
report those instead of judging them.

**Third review: one gap, closed** (simulation only). The page can be awake and still not register a touch. On glass that does not give, the encoders never see the pen go too low, so nothing stopped the motors before
the 6 mm floor. Now the arm stops when the goal gets 3 mm ahead of the pen: the motors aim at most 3.7 mm past the glass.
- *Pretend glass that does not give* (`check.py ipad recorded hard`) showed what the soft one hid: steering cannot reach its height
  there and pushes until its limit. Normal arm, press 1.5 mm: line off by about 0.5 mm, not 0.24, and the motors aim up to 6.5 mm past
  the glass. The real stylus lies somewhere between the two. On 21 Dec a press of 4 mm was fine; **6.5 mm has not been tried.**
- *Press 1.5 mm instead of 2.* The reviewer proposed 1 mm; here that broke 1 of 48 strokes on hard glass and a few on soft glass.
- *My hard glass flickered at first* and broke 4 to 6 strokes of 16 at any press: it worked out the hang from the previous position.
  Pieces of 0.00 s gave it away.
- The reviewer's scripts had tested the ordinary arm in the round before (the swap of the arm did nothing). My own checks with the
  recorded hang were not affected, and the corrected scripts agree with them.

**24 Dec, evening: the real arm holds the stylus, the real iPad shows the page.** First contact with the hardware in this project; nothing
drawn yet. The arm unfolded to the handoff pose, the jaws met the stylus at 1336, squeeze raised from 30 to 45 units because it felt loose
(the jaws had closed 1 deg further by then). The iPad page connects, 1180 x 820 in full screen, and one tap arrived.

**Erasing and saved sketches (Felix's idea).** Eraser for whole lines, Undo, Erase all, and a gallery that replays every sketch stroke by
stroke, erasings included. The server saves after every line, so nothing is lost by erasing, reloading or a restart.
- The arm must never meet the eraser: while it is on, or the gallery open, the page reports itself as not ready and the arm refuses to
  start. While the arm draws, the buttons are locked. An eraser touch is never reported as a touch.
- Tested in a headless Chrome by pressing the page's own buttons (15 checks); the buttons do not disturb the six tags.

**Guiding the arm by hand to calibrate (Felix's idea), instead of camera and ruler.** `arm/byhand.py`: four motors go loose, the person puts
the stylus on eight rings, and the joint angles plus the iPad's touches give pen length, place, turn and height together.
- Made-up arms with 0.4 deg of gear play: the pen would come down within 3.2 mm of its place and 1.9 mm of its height. Good enough for the
  powered taps to start from, not for drawing.
- With joint zeros 1 deg wrong, 3 of 12 were refused, because the glass then seems to lie below the table.
- *Mistake in my test:* the pretend person held the stylus more upright than the joints allow, and 9 of 12 good runs were refused.

**24 Dec, late evening: first taps and first circle on the real iPad.** Everything here is measured on the real arm unless it says otherwise.

![three attempts at the circle](docs/img/09_first_circles.png)

*The stylus works.* An Apple Pencil held along the jaws was felt in every real touch, always at its lightest reading (0.12). At a pen angle of
50 deg four taps landed 1 to 3 mm from where they were aimed.

*Upright is out of reach.* With the pencil along the fingers, 90 deg needs the wrist 15 to 22 deg past its stop, for any page of 7 to 12 cm. The
steepest angle that covers the whole page is 60 deg, with the iPad 4 to 5 cm closer. We draw at 50 deg, middle of the page about 29 cm out. Held across the
fingertips the pencil could stand within about 5 deg of upright (worked out, not tried).

*Mistakes of mine that cost most of the evening:*
- **Pencil length 7.4 cm entered, really about 9.4.** The tip came down early and slid over the glass. Then I blamed the pencil for having turned in the
  jaws; a picture in the same pose before and after showed that it had not.
- **Stops set tighter than this arm can meet.** They came from simulation, and at least six good touch-downs were stopped by them. With nothing touched, friction swings
  the motor loads by 9 to 16 % (limit was 6, then 12, now 20), and the tip hangs 11 to 30 mm below its goal over the same page.
- **Two bugs in new code.** After an early touch the arm believed it had lifted 6 mm when it had not; the limit on one step refused the jump. And a
  comparison with an old reading called a pen in the air "standing on something". The pretend arm now has a case for the first.

*The joints see the tip beside where it is.* Taps 95 mm apart on the glass looked 84 mm apart to the encoders. A rigid page leaves 6 mm;
evened out linearly over the page 0.8 to 1.5 mm is left. So the goals are now corrected from what the iPad felt (`trim`), and what the encoders should see is stored
separately (`eye`).

*The motors were at half their factory stiffness* (P gain 16; LeRobot sets that against shaking). That is why the first line left the glass after 1 cm, 14 mm
too high. At 32 the hang was a steady 14 to 16 mm and all six taps worked at the first try. `arm/stiff.py` changes it. Held still, the tip then moved by 0.5 mm.

| Circle | Press | Speed | Correction by encoders | Result |
|---|---|---|---|---|
| 1 | 1 mm, P 16 | 12 mm/s | on | 1 cm, then the tip was 14 mm too high |
| 2 | 4 mm, P 32 | 12 mm/s | on | 1.3 cm back and forth, then the floor limit |
| 3 | 4.5 mm, P 32 | 12 mm/s | off | 2.5 cm in 10 pieces, then the load limit |
| 4 | 4.5 mm, P 32 | 36 mm/s | off | **whole circle**, 17 pieces, three quarters unbroken |

- I suspected the correction of causing the shaking. Circle 3 shook without it, so it is not the main cause.
- Faster helped most, probably because sticky joints jerk at low speed. Not proven: one run each.
- Felix allowed more force, so the press may now go to 8 mm on the iPad, roughly 2 to 3 N (worked out from the sag, not measured).

*The dog stopped twice because Safari left full screen*, at its first stroke and then at its fourth. Safari takes a quick pencil stroke for its "leave full
screen" gesture; the page then jumps up on the glass and the arm rightly stops. Going back to full screen after the first time was no fix, and I started again
without one. Now the page never asks for full screen: it is placed on the glass itself, with Safari's bars counted in. The camera saw the tags within 0.1 mm of
where they had been in full screen, so the calibration stayed valid.
- The three finished strokes came out as long lines, off by 4.4, 1.8 and 1.8 mm (median).
- Press: 8 mm on the first try (the pencil skidded at about 104 mm/s as it landed), 4.5 mm on the second. One try each, so this does not show which is better.
- The elbow was at 61 C after about an hour; the program stops at 62. After six minutes away from the iPad, still
  holding the pencil, it was at 52, and it stayed at 50 to 52 through the whole dog.

*The whole dog, third try.* All 32 strokes, 74 pieces, 938 mm of line for 807 asked. Median 2.3 mm from the nearest wanted line, 90 % within 4.4, worst
5.9. This measure is kind: it takes the nearest line, not the right one. 3 % of the wanted lines have nothing within 5 mm. The
sketch comes from ControlSketch, which states no licence, so only the arm's own drawing is shown.

![the first dog, as the iPad received it](docs/img/10_first_dog.png)

![the arm above its first dog, photo by Felix](docs/img/11_first_dog_photo.jpg)

- *Curves came out as straight lines and steps.* From the joint readings: the base motor covered 82 % of the turn it was asked for (median) and stood still in 67 % of
  the readings where it should have moved. It lags by 0.6 deg, which is 3 mm at the pen. It was still at P 16: I had stiffened the shoulder, elbow and wrist and left the base out.
- `arm/stiff.py` now sets the base as well. Tried the same evening, below.

*Dogs two and three, the same sketch with the base motor stiffened too* (new taps first, since a stiffer base changes the calibration):

| Dog | Base | Press | Median off | 90 % within | Worst | Pieces |
|---|---|---|---|---|---|---|
| 1 | P 16 | 4.5 mm | 2.3 mm | 4.4 mm | 5.9 mm | 74 |
| 2 | P 32 | 4.5 mm | 1.4 mm | 3.6 mm | 6.2 mm | 76 |
| 3 | P 32 | 6 mm | 1.7 mm | 4.7 mm | 6.9 mm | 70 |

- I expected the stiffer base to cure the boxy lines. It did not: the base still stood still in 63 % of the readings where it should have moved (67 % before).
  Next idea: push it past the point where it sticks. Not tried.
- A run before dog 3 was stopped after four strokes; its first stroke had floated and drawn nothing, so the press went from 4.5 to 6 mm.
- One dog takes 3 min 21 s.
- *My mistake:* I left the arm holding above the iPad for about an hour. The elbow reached 63 C, over the limit of 62 at which the programs refuse to move,
  and it took a one-time exception, with Felix's OK, to bring it to its rest pose. The arm now goes to the rest pose after every drawing.

*Known failures in the checks, left open:* an elbow zero 4 deg wrong, three joint zeros wrong at once (3.5 mm instead of 3), an elbow hanging 3.5 deg on
paper, and the paper strokes at the new, further place (pen up to 0.4 mm above the paper). With very loose gears lines still break.

## 25 Dec 2026: from speech to a drawing

Felix changed the goal: say an animal, and the arm draws it. The brush plan is kept in `docs/plan_brush.md`. New code is in `speech/`; `speech/FORMAT.md` says how the pieces fit.

*Listening* (`listen.py`): Whisper large-v3-turbo on the Mac, 0.7 s a request. 18 of 20 requests right with computer voices and added noise. **Felix's own voice through the Mac's microphone: 20 of 20** (pass mark 18, reported by Felix).
- In silence Whisper made up "Thank you." and in noise it repeated one word 50 times, both with a no-speech score of 0. Its own score is no use here. Now repeats,
  sentences it is unsure of and the usual made-up thank-yous are thrown away, and the recorder reports when nobody spoke.

*The artist* (`net.py`, `train.py`, `evaluate.py`): the photo artist's network reading words instead of a photo, 21.1M weights. Not trained yet.
- Twelve animals and a tenth of the descriptions are never trained on; the trainer refuses to start if one gets in.
- Rivals fixed before training: look up the nearest stored drawing (of any animal, and of the same animal), and trace a fresh FLUX picture.

*The whole chain* (`talk.py`): works with an untrained network and a pretend arm. The real arm needs an accepted sketch and then a typed "go"; a spoken word alone never moves it.

*The picture trial* (one rented L40S on AWS, 400 pictures of 10 animals, traced into strokes):

| Prompt wording | Size | Usable of 100 |
|---|---|---|
| "line icon" | 512 | **99** |
| "fewer than 20 lines" | 512 | 92 |
| "sketch by an illustrator" | 512 | 59 |
| "fewer than 20 lines" | 768 | 97, at twice the time |

- *Two things broke first.* The trainer's padding check failed on the GPU: 16-bit rounding, not a leak (junk in the padding changes nothing, and in 32 bit the
  difference is 5e-7). And every convolution failed because the machine's own CUDA libraries clash with the ones torch brings; `unset LD_LIBRARY_PATH` fixed it.
- *The trial misled me.* Its ten animals are easy ones. One picture of each of the 108 showed what "usable" had hidden: a zebra and a tiger without stripes, a walrus
  drawn as a capybara, an axolotl as a mouse, a bee as a flower, and a ferret, a parrot, a cow and a hen with a head at each end. I stopped the full run after 544 pictures.
- *Fixes:* the picture maker is told what identifies each animal (`hints.py`; the training text stays plain), and bad pictures are thrown out: SigLIP 2 must rank the right
  animal among the first 3 of 120, and eyes far apart at the same height mean two heads (it found all four).
- *Did not work:* asking a vision model (Qwen3-VL 4B) whether there is a second head. It gave the four two-headed animals 0.22 to 0.61 and a normal stingray 0.78.
- *With the hints* the right animal ranks first in 88 % of pictures instead of 73 %, and in the first three in 98 % instead of 93 % (2 pictures of each of 108 animals).
  The first hints overdid it: solid black stripes and dozens of spots need more than 32 strokes, and zebra, cheetah, panda, peacock and porcupine lost every picture. Asking for a
  few outlined marks brought most back (12 pictures each): panda 10, peacock 8, porcupine 8. Zebra stayed at 1 until the tracer was allowed to leave stripes out: 7. Cheetah: 2,
  so it gets extra pictures. Animals left with fewer than 250 drawings are topped up automatically.
- Full run started 25 Dec, 01:28: 400 pictures of each of 108 animals.
- *Rehearsal:* while the pictures are drawn, everything after them was run once on 216 trial pictures (`gpu/rehearse.sh`). It found one thing: the routine that renders a sketch for the
  judge took 1.3 s on the rented machine's processor (0.1 s on the Mac), so scoring would have needed hours. Denormal numbers were not the cause; on the GPU it takes 0.03 s and the
  pictures differ by at most 1 grey level.
- The judge (CLIP) named 29 of 30 real traced drawings correctly, so the 80 % pass mark is within reach of a good model.

*Pilot training* (25 Dec, 02:25 to 03:30, beside the drawing of the pictures): 7,758 traced drawings, 40,000 steps. All numbers are on the tuning list, never on the test list.

| 216 new descriptions of seen animals | Right animal among 10 |
|---|---|
| artist, weights with the lowest held-back loss (step 15,000), guidance 3 | 75.0 % |
| artist, weights of the last step, guidance 3 | 70.4 % |
| rival: the closest training drawing of any animal | 77.8 % |
| rival: the closest training drawing of the same animal | **95.4 %** |
| the real drawings | 95.8 % |

- *It learns, and it overfits.* From step 15,000 on, the loss on held-back drawings rose from 1.40 to 3.56 while the loss on training drawings fell to 0.27. The later weights draw surer lines but
  follow the words less.
- *What is wrong with the sketches:* pose and proportions are fine, but lines that should meet do not, and faces are scribbles.
- *The simple rival is strong.* Looking up the closest existing drawing of the same animal is nearly as good as the real thing. For the 12 unseen animals nothing works yet (artist 26 to 31 %, rival 31 %).
- *Changes under test:* distort the drawings more (stretch, slant, smooth waves), more dropout and weight decay, a penalty for line ends that should meet; and after sampling, closing gaps up to
  6 mm and letting SigLIP 2 pick the best of 8 sketches (SigLIP is not the judge).
- *Best of 8 helps, closing gaps does not* (first pilot's weights, tuning list): at guidance 2 the judge names 70.8 % of first sketches and 81.9 % of the best of 8; for unseen animals 26 and 36 %.
  Closing gaps looks neater to the eye but scored 1 to 7 points lower in three of four comparisons, so it is off unless the final weights say otherwise. (Its first version also merged the
  halves of small eyes into a point.)

*Second pilot* (25 Dec, 03:35 to 04:48): the same 7,758 drawings and steps, with stronger distortion, dropout 0.2, weight decay 0.05 and the penalty for line ends that should meet.

![the same 14 requests: first pilot above, second pilot below](docs/img/12_pilot_recipes.png)

- The judge sees no difference: 73 % for the first pilot's best weights and 73 % for the second pilot's last ones (guidance 3, two sketches per text). The eye does: the second recipe draws closed
  outlines and real eyes. So neatness is now measured too, as the share of line ends that touch no other line within 2 mm:

| | Right animal | Loose line ends |
|---|---|---|
| first pilot, lowest-loss weights | 73 % | 61 % |
| second pilot, lowest-loss weights | 71 % | 38 % |
| second pilot, last weights | 73 % | 37 % |
| the same, gaps up to 6 mm closed | 70 % | 10 % |
| the real drawings | 95 % | 11 % |

- The lowest held-back loss picks weights that are too early for this recipe, so the final training keeps several checkpoints. **Rule for choosing, fixed at 05:00 before the final training**
  (`choose.py`): among all settings within 2 points of the best score on the tuning list, take the one with the fewest loose ends.
- *Did not help:* steering away from an earlier, weaker checkpoint ("autoguidance": 57 to 68 %, no neater), and blurring a finished sketch to let the model redraw it (62 to 72 %, 28 to 32 % loose ends).
- The amount of data looks like the limit now: two quite different recipes end at the same score.
- *Gap closing repaired:* it used the same 6 mm reach on a 9 mm eyebrow as on the back of a horse and tangled faces. Limited to 35 % of the shorter stroke's length it costs nothing any more
  (judge 71.0 % against 70.8 % without, loose ends 11 % against 35 %; three sketches per text, tuning list).

*The training set* (finished 25 Dec, 06:22): 32,448 pictures, 300 of each of 108 animals; 29,870 (92 %) became drawings. Thrown out: 829 with too many lines, 818 with a head at each end, 564 that
look like another animal, 367 for other reasons. The run stopped at 300 per animal instead of 400, because the pilots had slowed it down.

![a random sample of the drawings; red titles are animals that the artist never sees](docs/img/13_training_drawings.png)

- Cheetah (17 drawings), zebra (155) and peacock (167) lost the most, to spots and stripes, and get up to 400 extra pictures each.
- All 40 pictures of the unseen leopard failed for the same reason. The test would have covered 11 unseen animals without a word about it; the leopard is now asked for all the same.
- Test list: 216 new descriptions of the 108 animals (2 each) and 216 of the 12 unseen ones. Tuning list: as many others.

**The final test** (25 Dec, 07:52 to 08:26)

*Training:* 100,000 steps on 27,265 drawings (after the doodle warm-up), the second pilot's recipe. The loss on held-back drawings was lowest at step 25,000 (1.42) and rose to 2.00 by the end, while the
distance to the held-back drawings kept shrinking a little (5.4 to about 5.0 mm). So four checkpoints went into the choice.

*Choice by the rule fixed before training:* step 80,000, guidance 2, gaps not closed, best of 8 (86.1 % on the tuning list, 22 % loose ends). The best score was 86.6 %, so 84.6 % was
needed. The neatest settings, gaps closed and 7 % loose ends, reached 84.3 %: they missed by one drawing of 216. The rule stands as written.

*Test list, used once.* The judge (CLIP) picks the animal out of 10, so chance is 10 %. 216 requests per column, 95 % intervals in brackets:

| | Trained animals, new descriptions | 12 animals never trained on |
|---|---|---|
| trained artist, first sketch | 77.8 % (72 to 84) | 25.5 % (13 to 40) |
| **trained artist, best of 8** | **84.3 %** (78 to 90) | **32.9 %** (18 to 49) |
| rival: closest training drawing of any animal | 84.7 % (79 to 90) | 38.9 % (27 to 51) |
| rival: closest training drawing of the same animal | **92.1 %** (88 to 96) | cannot exist |
| rival: a fresh FLUX picture, traced | 88.0 % (83 to 93) | 76.4 % (59 to 90) |
| rival: the best of 4 of those | 89.8 % (85 to 94) | **84.3 %** (70 to 95) |
| the held-back drawings themselves | 91.7 % (87 to 96) | 92.9 % (86 to 98) |

![seven random requests each for trained and unseen animals; four methods side by side](docs/img/14_final_test.png)

- *The artist passes the mark set beforehand (80 %) and still loses.* Looking up a drawing is 7.9 points better (95 %: 3.7 to 12.5), and cleaner: 11 % loose ends against 24 %.
- *It did not learn to draw animals it never saw.* Goose, ladybug and guinea pig come out right about 7 times in 10, hyena, iguana and leopard never. It draws a general four-legged or upright body.
- More data did help: 7,758 drawings gave about 80 % with best of 8 on the tuning list, 27,265 gave 86 %.

*What the arm will draw from now on* (`speech/library.py`): as agreed in the plan, the winner is used. The library holds 28,065 traced drawings of 119 animals, 11 of the 12 "unseen" ones included.
Only the leopard is missing.
- *Matching by words instead of by the text model.* The tested lookup got the animal right but the pose only 69 % of the time ("a dromedary lying down" gave a standing one). Counting shared words, pose words three
  times and moods half, finds the pose asked for 97 % of the time. Weights set on the tuning list; on the test list the judge gives 94.4 % for the best match, and 91.7 % with SigLIP choosing among the best 8: no real
  difference to the 92.1 % of the tested one. (Corrected at 09:40: this entry said the program lets SigLIP choose. It does not, it takes the best match.)
- *My mistake, found by looking:* the first library file stored strokes as 16-bit numbers up to 1.0, but control points go up to 1.5. In 29 % of the drawings they wrapped round and drew lines across the page.
  Fixed, and all drawings compared with the originals (largest difference 0.004 mm). No score was affected; they used the original numbers.
- *Heads at both ends:* the filter from last night misses them when only one eye was drawn. 28 camels, horses, goats and sheep were dropped by shape. A few good ones went too, and some bad ones surely remain.
- A request takes about a second (the trained artist: 4 to 8). Anything outside the 119 animals goes to the trained artist, with a warning that it is a guess.

*Cost:* one g6e.xlarge for 7.5 hours, about $14 of the $30 allowed (from the hourly price, not from the bill).

*Not done yet:* Felix naming the drawings without seeing the words (`quiz.py`), and the arm drawing five spoken requests.
*Open question:* for other animals, FLUX plus tracing is clearly the best method here. It could run on the Mac, which has not been tried.

**A page to watch it all** (25 Dec, 09:14 to 09:30, asked for by Felix)

`live/` is one page with one big picture: the drawing (blue asked for, black drawn, with "line 20 of 32" while the arm works), the table camera, the gripper camera, or an update. Updates are added with
`node live/post.js "Title" "Text" [picture]`. A camera is open only while somebody looks at it, and only this Mac can open the page. Table camera about 12 pictures a second, gripper 15.
- Tried in a headless browser with a pretend iPad; not yet with the real arm drawing.
- *Voice* (09:40, `speech/voice.py`): "Say an animal" opens the Mac's microphone for one sentence and shows the drawing 3.5 s after the click for a short sentence, 6 s the first time while Whisper loads. An unknown
  animal, silence and a blocked microphone each get their own message. The page cannot move the arm; that still takes `talk.py --arm` and a typed "go". Tested with recorded sentences in place of the microphone.
- *Found on the way:* the arm's drawings were saved as "drawn by hand" because `rig.py` emptied the page a second time without a name. That also let anyone erase the page while the arm drew. Fixed; a drawing
  asked for in `talk.py` now carries its words as its name.
- *To look at before the next arm session:* `check.py rig` fails 2 of 18 checks (touching five points, paper strokes up to 3.6 mm deep). The version before today's change fails the same two, so it is older.
  Looked at in the evening: both are near misses in the paper mode (plane 1.03 mm off with 1.0 allowed; a stroke that just loses the paper). The three iPad checks pass. Not a reason to wait on the iPad.
- *The table camera went dead at 23:54:* ffmpeg ignored the polite request to stop and five of them blocked the camera. The page now ends them the hard way.
- *Empty jaws stop at 1340, with the taped pencil at 1348 (1336 last night):* `grip` cannot tell whether it holds anything. Look with the gripper camera.

**26 Dec, 00:00: calibrated again, with the iPad closer** (pencil clamped by Felix, taped, squeeze 45)

- *Pencil length without a ruler:* the table camera's picture against the length worked out from the joints agrees with last night's 9.4 cm.
- *Pencil at 61 deg instead of 50.* The iPad lies 26.3 cm out (29 last night), where 50 deg is out of reach for the shoulder at the near edge. At 61 every joint keeps 10 deg or more.
- *Only 4 of 6 tags readable:* Safari's bar covers part of the upper two. Four are now enough for the rough look.
- *Five touches at stiffness 32, no false stops:* on a plane within 0.8 mm, 1.1 mm left over the page after correction; back at the first point 0.6 mm beside the first tap and 0.3 mm in height. The iPad did not slide.
- `byhand.py` now waits for a push on the arm before the motors go loose, so that it cannot drop when nobody holds it. (Not used: Felix preferred the touches.)

**26 Dec, 00:05 to 00:41: the first spoken requests on the iPad, and a correction for the sticking joints** (`arm/steady.py`, `arm/joints_model.py`)

![the first fox and the last one](docs/img/16_fox_before_after.png)

Blue is what was asked for, red what the iPad received. Each line is measured against its own line, as RMS (stricter than the medians of 24 Dec, which took the nearest line).

| Drawing | Correction | Lines drawn | Ink off its line | Worst line |
|---|---|---|---|---|
| "a white fox" | none | 27 of 31 | 4.9 mm | 7.0 mm |
| the same, trial 1 | first version | 31 of 31 | 2.4 mm | 5.3 mm |
| "a cat" | second version | 17 of 20 | 1.1 mm | 1.9 mm |
| the fox, trial 2 | third version | 31 of 31 | **0.8 mm** | 1.2 mm |

Only lines that left ink are counted. One drawing each, and the fox was also one of the two drawings the correction was tuned on. The cat was not.

*Where the 4.9 mm came from.* 5.2 mm was one shift: pressing pushes the tip outwards (3.6 mm at 4.5 mm of press, 5.2 at 6). Only 1.4 mm was shape. Since 24 Dec I had blamed the base motor for nearly all of it.
- *The encoders see the stairs:* within a line they agree with the ink to 0.3 to 0.5 mm. They do not see pencil and jaws give: 8 to 12 mm outwards per cm they see the tip below the glass.
- *A model of the joints* (stick, rub, lag, load, a springy glass; 16 numbers, fitted in 25 s on the Mac) predicts lines it was not fitted to within 0.7 mm, where the goals are 7 mm off. No GPU needed.
- *The correction:* goals run ahead of the lag, are pushed past the friction, drawn back as they press, and corrected from the encoders 50 times a second. Tuned in the model with friction, load and delay varied.

*What went wrong on the way:*
- **Four lines of the first fox were never drawn,** refused as too fast for the joints. I had checked them at the slower default speed and reported nothing wrong. Such lines are now drawn slower.
- Trial 1 let the correction move a joint by 3 deg at most. The ears needed more, and those lines were the bad ones (2 to 5 mm). Now 5.5.
- Its outward part reacted too hard and drew saw teeth, which the model did not show. Now half as strong.
- Several degrees of correction lifted the goal by 2 mm near the arm (part of the cat's ear is missing). The goal is now put back to its planned depth.
- **The pencil hops as it lands,** and sometimes the iPad feels nothing afterwards: three lines of the cat left no ink. A line with less than half its ink is now drawn again, twice at most. That saved 3 of 31 lines of the last fox. A softer landing would be the real cure: not tried.
- The iPad reloaded its page by itself at 00:25, and the arm rightly refused to start. The iPad had moved by 1 mm.
- **Trial 1 aimed up to 9.1 mm under the glass, 8 mm being allowed:** my limit was set at 9. Nothing was damaged. The later drawings stayed at 7.1 or less, and the limit is now 7.9.
- One gripper reading of 56 C was a glitch; six more said 45.

*Left:* small stairs on slanted lines, square eyes, 88 pieces for 31 lines.

**26 Dec, 00:55 to 01:20: a Send button, and the voice in the video** (asked for by Felix; `live/server.js`, `live/index.html`, `arm/send.py`, `live/check.js`)

The page can now do the whole thing: say an animal, look at the drawing, press Send. Before, somebody had to start the arm in a terminal. The list of updates is gone from the page.
- *Send* runs photo pose, a look at the iPad with the table camera, the drawing with the correction, rest pose. It refuses when the drawing on show has changed, the iPad's page is closed, the arm is at work, or the iPad lies more than
  5 mm beside its calibrated place. A spoken word alone still cannot start a motor, and only a click on the page itself can, not another website.
- *Stop* (or Esc) lifts the pencil and holds. Nothing moves after that until "To rest pose" is pressed. If the page's server ends, the pencil goes up too; a restarted server finds the drawing under way.
- *The video:* from the click on "Say an animal" the table camera is filmed and the sentence kept. After the drawing: `clip.mp4`, first the voice over the table as it was at that moment, then the drawing in 20 s. All in `runs/`, on this Mac only.
- *Found by the pretend run* (25 checks and clicks in a real browser; pretend arm, iPad and microphone): Esc in the first half second after Send was ignored; Send was refused without a hint while the last film was being saved. Both fixed.
- *`draw.py` ends with 0 after a stop too,* so `send.py` reads what it printed. Going by the number, the arm would have moved on after Stop.
- First used with the real arm at 01:16, see below.

**26 Dec, 01:07 to 01:35: "a tiger" and "a penguin", asked for and sent on the page** (both on the first try, filmed for X)

| Drawing | Lines | Ink off its line | Without the common shift | Worst line | Drawn again by itself |
|---|---|---|---|---|---|
| "a tiger" | 30 of 30 | 1.4 mm | 0.95 mm | 4.9 mm | 1 line |
| "a penguin" | 21 of 21 | 1.8 mm | 0.70 mm | 2.4 mm | 2 lines |

RMS, one drawing each. Neither was used for tuning. The penguin lies 2 mm too far up on the page as a whole. The correction's bend was learned with the iPad 1 cm further to the side, which may be why: not checked.
Spoken requests drawn so far: four (fox, cat, tiger, penguin) of the five planned.

- *The iPad had been pushed 11 mm.* New calibration: taps within 0.7 mm of a plane, first point again 0.6 mm off. The first attempt met no touch and stopped by itself 12 mm below the expected height: **the pencil was switched off.** Tap it before a session.
- **"Tiger" was not heard** when said the moment the microphone opened: the first quarter second was taken for the noise of the room. Now the quietest fifth of the recording counts as the room. My first version of that ended
  2 of 20 sentences too early, found by comparing old and new on every recording. Now 180 sentences in three levels of noise: none missed, none cut short.
- *A stray line above the tiger's ear:* the pencil dragged about 1 cm on the glass while lifting off. Not fixed yet; the next thing to look at, with the hop at landing.
- *Films of the screen:* `live/record.swift` records one window and the microphone, nothing else. A window behind others stops being painted, so the page has to stay in front: the tiger's last four lines are missing on the film of the page.

**26 Dec, 01:35 to 02:20: the two videos, and folding the arm with the pencil in**

- *The videos* (`docs/video/penguin_with_voice.mp4`, `tiger_with_voice.mp4`) put the film of the page beside a phone's film of the arm. The two were lined up by their sound. What was changed in them: speed (2 and 12 times, written in the
  picture; the sentence 15 % faster), the loudness of the voice, and the start of the page, where an older drawing or the calibration's dots were painted over in grey. The first second is a still of the finished drawing. In the tiger's
  video the page stands still at line 26 of 30 for the last two seconds.
- *Folding with the pencil in* (`rig.py upright`, then `rig.py fold`): the old `park` wanted the pencil out, which means taking the tape off, and it moves the jaws. `upright` only lifts the tip, to 45 cm above the arm's own base.
  `fold` goes back onto the arm's own stops and switches the motors off, jaws untouched. The first version stopped the elbow at the 75 deg of `configs/rest_pose.json`, and the forearm stayed hanging in the air with the motors off (seen by
  Felix), with the pencil 8 cm behind the base. Now the elbow goes to 90 deg: the forearm lies lower and the pencil stands above the base (all worked out from the joint angles, about 40 cm up). Both used once on the real arm. The jaws read 1374
  afterwards instead of 1331, a little looser: calibrate again before the next drawing.
- *My mistake:* the change of 01:39 went to GitHub while the page's own check was failing. The check had been given a film from before the iPad was moved. With a film of the same night all 25 checks pass, without any change to the code.

**26 Dec, 12:10 to 14:00: two dogs, half a platypus, and where the bumps come from** (`arm/draw.py`, `arm/steady.py`, `arm/bumps.py`, `arm/trial.py`)

![the first dog of the day: every piece of ink in its own colour, green where it starts, red where it ends](docs/img/19_dog_faults.png)

Felix found the dog too bumpy and asked for a redo. All numbers are from the raw ink, one drawing each. "Extra ink" is how much longer the ink is than the line asked for: hooks and stairs. A miss is a try after which the iPad had hardly any ink.

| Drawing | Press | Landing | Misses | Bumps | Extra ink a line | Streaks |
|---|---|---|---|---|---|---|
| "a dog", first | 7 mm | about 4 cm/s | 3 of 27 tries | 0.32 mm | 12.9 mm | one of 15 mm |
| "a dog", second | 7 mm | about 4 cm/s | 9 of 32 tries, one line missing | 0.32 mm | 11.2 mm | none |
| "a platypus", stopped by Felix after 12 of 23 lines | 8.5 mm | 1.3 cm/s | 0 of 15 tries | 0.40 mm | 30.0 mm | 5 of 15 tries |

*Three faults, seen by laying the ink's clock over the arm's:*
- *Ticks and hooks:* the pencil hit the glass 0.55 s before the line, bounced, then wrote while it was pressed in, standing still. After some bounces the iPad felt nothing for the whole line, although the joints saw the pencil 2 mm under the glass.
- *Streaks:* while the pencil lifted off, the correction went on correcting and flung it 6 to 15 mm away.
- *Stairs:* the joints stick and let go. The goals themselves are nearly smooth.

*Tried and taken out again:*
- **Smoothing the ink on the iPad** after each line, and cutting off its landing and lift-off. It looked much better and hid what the arm really does. Felix: "make it more accurate to what it actually drew". The page shows the raw ink, as before.
- **8.5 mm of press.** Felix asked for more force because lines went missing. The missing came from the bounce, not from too little force: more force brought streaks and more bumps. Back to 6.5 mm.
- *A small circle added to the goals,* 12.5 times a second, to keep the joints from sticking: in the model it added bumps at every size (0.3 to 1 mm). Never sent to the arm.
- *Stiffer motors than the factory's:* the model cannot answer that, since it does not calibrate again. Not tried.
- *The model of the joints gets the place of the ink right but not the bumps:* it says the correction takes bumps away, and the fox drawn with and without it does not show that. Bumps have to be judged on the real arm.

*New, in the model and on the pretend arm only so far:* the pencil meets the glass at 1.3 cm/s, presses in and lets go while the line is already moving, and the correction is held still during lift-off. In the model, ink left while landing falls from 1.9 to 0.7 mm a line.
`trial.py` draws the same six lines with five settings, the first one twice, and measures them.

*My mistakes:* I ended the recording of the platypus in the middle of the drawing because I took the arm to be idle without checking. And the pencil fell asleep once in a break of 15 minutes, which cost two calibrations: tap it first.

**26 Dec, 13:48 to 14:20: the landing settled on the real arm, and a third dog** (`arm/trial.py`, `arm/draw.py`)

New calibration first: five taps within 0.1 mm of a plane, the first point again 0.1 mm off. Then the same six dog lines per setting, raw ink, one run each:

| Setting | Bumps | Off its line | Extra ink a line | Drawn again |
|---|---|---|---|---|
| new: 6.5 mm of press, line starts at 2.9 mm | 0.28 mm | 1.13 mm | 8.5 mm | 3 |
| the same again | 0.31 mm | 1.04 mm | 10.3 mm | 0 |
| gentle: a third of the correction at once | 0.33 mm | 1.12 mm | 7.7 mm | 0 |
| slow: 18 mm/s | 0.29 mm | 1.03 mm | 12.3 mm | 2 |
| fast: curves at 150 mm/s2 | 0.28 mm | 1.02 mm | 6.6 mm | 2 |
| light: 5.5 mm of press | 0.29 mm | 1.12 mm | 9.8 mm | 0 |
| **firm: fully pressed in for 0.2 s before the line starts** | 0.34 mm | 0.97 mm | 11.6 mm | **0** |
| firm again | 0.31 mm | 1.00 mm | 10.3 mm | **0** |

- *No setting changes the bumps* by more than chance (the same setting twice: 0.28 and 0.31).
- *Moving off before the pencil is pressed in* was my idea of the noon break, and it loses lines: 7 of 43 tries. It makes two or three taps of 0.03 s, and then the iPad feels nothing. Pressed in first: 0 of 12. That is the standard now.
- *The filmed dog with it* (24 lines, all on the page, no streak, 1 line drawn again):

| Whole dog, 24 lines | Bumps | Off its line | Extra ink a line | Drawn again |
|---|---|---|---|---|
| first (7 mm of press) | 0.32 mm | 1.36 mm | 12.9 mm | 3 |
| second (7 mm) | 0.32 mm | 1.38 mm | 11.2 mm | 8, one line missing |
| third (6.5 mm, firm) | 0.31 mm | 1.17 mm | 11.6 mm | 1 |

- **Not smoother.** On the six lines of the trial the bumps had looked a quarter smaller than in the morning. On the whole dog that is gone: 6 lines are better than in both earlier dogs, 6 are worse. Six lines were too few to promise anything.
- *What is left to try:* many of the ticks sit where one line ends and the next begins. Drawing lines whose ends meet in one go, without lifting, would take most of those landings away.
- *My mistake:* I asked the arm for its temperatures while it was drawing. Nothing happened, but two programs on one cable can make it stop. While it draws, only the page is asked.

**26 Dec, 15:22 to 16:00: a platypus and a shark** (said on the page, drawn with Send, filmed with a phone)

| Drawing | Lines on the page | Drawn again | Bumps | Off its line | Extra ink a line | Stray ink |
|---|---|---|---|---|---|---|
| platypus, 15:22 | 23 of 23 | 1 | 0.34 mm | 0.94 mm | 11.7 mm | 0 |
| shark, 15:58 | 16 of 16 | 1 | 0.34 mm | 0.95 mm | 12.4 mm | 0 |

- *The settled landing holds:* with the third dog that is 63 of 63 lines on the page, 3 of them drawn twice. The bumps are as big as before.
- *The iPad had moved 16 mm* between the two. The check before drawing saw it. Two calibrations: the first came back to its first tap 1.0 mm beside and 1.7 mm in height, the second 0.6 and 0.8 mm. The second one was used.
- *The videos:* the phone's film is held still on the iPad's tags, 12 times as fast, then the close-up at the end. If the crop reaches above the film's edge, the arm gets a smear there: crop lower.
- *My mistake:* the screen was not being recorded when the platypus was drawn, because I was waiting for a go that had been given. Its video starts with the real voice and the real sketch on a plain card instead of the page.
- *Cleared up:* the five finished videos are in the release `videos`. The raw films of 24 to 26 December were taken off the Mac, except the table camera's film of the shark, which `live/check.js` can use. The strokes, the ink and the arm's logs of every drawing are still there.

**26 Dec, 21:25 to 21:35: a kangaroo** (31 of 31 lines, 1 drawn again, nothing recorded on purpose)

- *Calibration:* the iPad had moved 8 mm. The arm came back to its first tap 0.3 mm beside, but the touches lie 2.1 mm off a flat plane, twice in a row (0.6 mm before the shark). Something may lie under the iPad.
- *Result:* bumps 0.35 mm, 1.26 mm off its line (the shark: 0.34 and 0.95), no stray ink. Two lines have a gap, 33 % and 14 % of their length.
- *All animals in one place:* [docs/animals](docs/animals) has the raw ink, the sketch and the pictures of all eight.
