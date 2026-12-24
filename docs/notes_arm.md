# Notes: the arm side (`arm/`)

23 December 2026. Code and dry runs only: the arm was not moved, no port and no camera was opened.

| File | What it does |
|---|---|
| `page.py`, `setup.json` | where the page lies, pen angle, measured pen length, paper height, sag trim; placement search |
| `draw.py` | one stroke -> checked, timed joint path; `preview`, `air`, `paper` |
| `rig.py` | everything that moves the arm: handoff, grip, point, touch, strokes, stops |
| `photo.py`, `sheet.pdf` | the sheet to print, camera picture -> flat page, synthetic test |
| `geom.py`, `kin.py` | arm geometry with a pen, closed form; `kin.py` is a copy of the Geometry Dash one |
| `check.py` | the dry-run checks below |
| `session_strokes.py`, `session/` | the first session's strokes: 33 marker, 96 brush, each with a label, sheet and place in the order; `--join` puts several runs into one `session.npz` |
| `SESSION.md` | the first real session, step by step |

From Python: `draw.plan(ctrl, Setup.load(), "paper")` gives a path or raises `draw.Refused` with the reason.

## Choices

- **The page's top is the edge nearest the arm.** Page x runs to the arm's left, page y away from the arm. The drawing is upright in the scene camera's picture. It also fits the gears: moving in from the page's top left and then lowering the pen turn the shoulder and elbow the same way, everywhere on the page. With the top at the far side they would turn back at the touch.
- **Placement for a 9 cm pen** (assumed, not measured): page centre 26 cm in front of the turning axis, pen 67.5 deg below level, leaning back 3 deg per cm of lift. Straight down is not possible over a 12 cm page.
- **A shorter pen is better.** Steepest angle that keeps 10 deg of margin, and 5 deg with everything 1 cm off (`page.py --search --out N`):

| Pen past the fingertips | Angle below level | Page centre from the axis |
|---|---|---|
| 9 cm | 67.5 | 26 cm |
| 8 cm | 70 | 24.5 cm |
| 7 cm | 72.5 | 23.5 cm |
| 6 cm | 75 | 22.5 cm |
| 5 cm | 77.5 | 21.5 cm |

- **Marks:** ten 30 mm ArUco tags outside the drawing area, not the paper's corners. Each says which it is, four may be hidden, and the table's colour does not matter.
- **Finding the paper** needs a person: the arm lowers 0.5 mm per Enter until a strip of paper is pinched. On 21 Dec, 4-5 mm of pressing did not show in the motor loads.

## Dry-run numbers

| Check | 12,800 real sketch strokes | 2,000 `sim.random_strokes` |
|---|---|---|
| Planned / refused | 12,800 / 0 | 2,000 / 0 |
| Arithmetic error | under 0.001 mm | under 0.001 mm |
| Error after rounding to motor units, median / 95% / worst | 0.19 / 0.28 / 0.48 mm | the same |
| Nearest to a joint limit (itself 5 deg inside the stop) | 22.7 deg | 23.0 deg |
| Fastest joint, drawing / travelling | 11.9 / 45 deg/s | 11.7 / 45 deg/s |
| Seconds per stroke, median (5-95%) | 7.7 (6.4-9.8) | 6.9 (5.8-9.6) |

32 strokes take 4.2 min without the photos. The sketch strokes in that file are already cut to a 4.8 mm margin, so none left the page; made-up strokes that do are refused.

## The arm's play and lag, from old recordings

Goal against measured angle in 75,000 frames of this arm (`~/so101/data`: `block_to_bin`, `hv_base`, `hv_pilot_base`), fitted while a joint moved steadily. Holding objects and gravity are mixed in, so the shoulder and elbow numbers are rough.

| Joint | Half the play, deg (three sets) | Trails by |
|---|---|---|
| base turn | 0.16 / 0.23 / 0.22 | 110 ms |
| shoulder | 0.95 / 0.10 / 0.03 | 100-129 ms |
| elbow | 0.04 / 1.10 / 1.19 | 92-132 ms |
| wrist bend | 0.44 / 0.36 / 0.47 | 99-109 ms |

(The trail includes up to one 33 ms frame between reading and sending.) At rest the base turn stops up to 0.5 deg from its goal, 2 mm at the page.

Worked through to the pen (`check.py servo`), compared with `sim.py` with only its play, lag and wobble switched on:

| | This arm, small / large play | sim.py |
|---|---|---|
| Lost motion when page x reverses | 0.9-2.0 / 1.8-4.2 mm | 1.0 +/- 0.5 mm |
| Lost motion when page y reverses | 2.4-3.3 / 1.3-9.7 mm | 1.0 +/- 0.5 mm |
| Pen off the wanted line, median | 0.87 / 0.87 mm | 0.32 mm |
| Pen off the wanted line, 95% | 1.6 / 4.1 mm | 0.92 mm |
| Pen height wanders along a stroke | +/-0.7 / +/-2 mm | not modelled as such |

- `sim.py`'s spread of play is too narrow, and it should differ between x and y. Suggested: x 1.8 +/- 0.8 mm, y 3 +/- 1.5 mm.
- Trailing by 85 ms at 12 mm/s is 1.0 mm along the line, inside sim.py's 0.8 +/- 0.4 mm. Drawing at 8, 12 or 25 mm/s changed the path error by under 0.1 mm in this model, because corners are slowed anyway.
- The rounding of motor goals (0.19 mm) is a fixed pattern of steps, not noise. sim.py has no such term; its random part is 0.29 mm.
- The mount must give by about 3 mm, or the line will break where the pen rises. The taped Pencil of 21 Dec did.

## The camera

Synthetic pictures (12 per row in the first table, 3 in the second), random turn, roll and lens bending; softness and sharpening copied from a real 1280 x 720 picture of 22 Dec.

| View | Flattening error, median / 95% / worst |
|---|---|
| 38 deg, 78 cm, all tags | 0.08 / 0.16 / 0.21 mm |
| 38 deg, 78 cm, four tags hidden | 0.14 / 0.27 / 0.39 mm |
| 60 deg, 78 cm | 0.08 / 0.12 / 0.13 mm |

| View (78 cm) | Pixels per mm, across / away | Line position, 95% | Paper between two 1 mm lines, 1 / 1.5 / 2 mm apart* | Shift per mm the paper lifts |
|---|---|---|---|---|
| 38 deg | 1.37 / 0.84 | 0.46 mm | 6 / 43 / 77% | 1.3 mm |
| 50 deg | 1.37 / 1.05 | 0.36 mm | 52 / 80 / 99% | 0.8 mm |
| 60 deg | 1.37 / 1.18 | 0.25 mm | 59 / 93 / 109% | 0.6 mm |
| 75 deg | 1.37 / 1.32 | 0.17 mm | 72 / 102 / 111% | 0.3 mm |

*Lines running left to right in the picture; 0% = merged, 100% = clean paper. Lines running away from the camera are clear (77% or more) at every angle.

- **38 deg finds a single 1 mm line but merges close ones** (whiskers, doubled outlines). Look down 60 deg or more.
- By the 20 Dec table-to-picture map, the camera's axis points 38 deg down but the page sits low in the picture, so it is really seen at about 50 deg (1.42 / 1.11 px per mm). The far tags then reach row 706 of 720: the camera has to be re-aimed for the 9 cm pen.
- A sheet printed 4 % small, like the last one, puts everything 2.2 mm off (median) unless `--bar` is given.

## Tried and changed

- **The pen lean stopped at the paper.** The elbow then turned back 1 deg just at the touch. It now carries on through the touch.
- **First descent of `touch` stopped 4 mm above the expected height.** With a marker 10 mm longer than measured, the pretend arm pressed 3.7 mm before anybody pressed Enter. It now stops 12 mm above for the first point.
- **A 6 mm floor for the first touch** was too tight when ruler and table errors add up (the pretend marker was 4 mm short): 10 mm for the first point only, 6 mm after that.
- **Load stop against a 20 mm obstacle:** the pretend arm pushed 19 mm into it, 16 mm after reading the loads 25 times a second. That model of the loads is a guess. Do not count on the load stop; the floor is the protection.
- The search first put the page where the margin was best as placed; 1 cm of error then left corners out of reach. It now picks the distance that is safest when 1 cm off.

## Not known until the arm moves

- Marker length, how its mount gives, and how much ink the 2 mm press puts down.
- Sag over the page (1-2 cm expected). Until `touch` has run, air mode's 3 cm may really be 1-2 cm.
- Real play and lag with a pen on paper, and any shaking at 12 mm/s.
- Loads while drawing: the 12 % stop is untested and may trip for no reason or too late.
- Whether the photo pose clears the real camera's view, and the wrist camera's cables in it.
- Flattening on real paper: curl, glare and the camera's focus are not in the synthetic pictures.

## Brush pen

Still dry runs only. "Pretend arm" is the real driving code (`rig.py`) against made-up servos with this arm's measured lag and play; `check.py height`, `check.py brush`, `check.py rig`.

### How well can pen height be controlled?

**Not well enough to trust without measuring it. This is the weakest point of the plan.** The planned height is right to 0.13 mm (worst of 600 strokes). What the arm makes of it is not:

| Pretend arm, 24 strokes | Depth off, rms | 5% to 95% | Two copies of a stroke differ by | Steps told apart in 3 mm |
|---|---|---|---|---|
| Goals only, play in the elbow (two fits) | 0.73 / 0.67 mm | -1.1 to +1.5 mm | 0.20 / 0.17 mm | 2.5 / 2.7 |
| Steered by the encoders, the same | 0.60 / 0.41 mm | -0.7 to +1.4 mm | 0.28 / 0.22 mm | 3.0 / 4.2 |
| Play in the shoulder, steered or not | **stopped while priming: more than 5 mm deep** | | | |

"Told apart" means 2.8 standard deviations between steps, 1 + 3 / (2.8 sd). So **two to four pressures: light, middle, heavy.** The old recordings do not say whether the play sits in the elbow or the shoulder; three data sets disagree. If it is the shoulder, the session cannot be drawn with a 3 mm press at all.

What this arm's own recordings (Geometry Dash, read only) say:
- **Same motion, same place: 0.16 mm** (standard deviation of the hover height, median of 34 runs, 504 taps, the first two of each run left out; range 0.08-0.33). The first taps of a run differ by up to 3-4 mm.
- **From above against from below: 3.5-4.4 mm apart** for the same goal.
- 1 mm goal steps in one direction gave 0.3-1.2 mm steps, always the right way round. The first 3-6 mm after turning back gave almost none.

The arm repeats itself; it does not obey. The error comes from direction and pose, so it is nearly the same each time.

**What helps, best first**
1. **Use the measured pressure, not the asked one, in every model.** The encoders sit on the joint side of the gears, so they know the height to about 0.1-0.2 mm even when the arm misses it (bending of the plastic is the part they miss). `session.npz` has it as `measured`, (N, 20, 3), at the points of `brush.curve`; `cmd_measured` is the nearest cubic, 0.3 mm off.
2. **Steering by the encoders** (built, on by default, untested on the arm): a sixth to two fifths less error.
3. **A longer brush and a deeper press.** 5 mm instead of 3 gives 1.7 times as many steps for the same error. Needs 11 mm of soft tip.
4. **Stiffer motors.** LeRobot sets the position gain to 16, half the factory's 32. Doubling it should about halve droop and play (0.52 to 0.39 mm in a simpler model). It may shake, and it is stored in the motors, so it changes every other project on this arm: Felix's decision.
5. **Five touch points** are needed but only fix the tilt of the paper, not play. The brush must come down the same way as in a stroke while touching; coming down the marker's way was 2-4 mm off.
6. **Slower strokes: no gain** (12 against 6 mm/s: the same within 0.05 mm with goals only, 0.06 mm better steered). Play does not depend on speed.
7. **A softer mount: do not.** It helps a marker keep contact. For a brush it adds a second unknown spring in series with the bristles.

### A trap for the decision

68-96% of the height error is the same in both copies of a stroke. `gate.py` counts whatever is wrong in the same way twice as learnable, so it can take the arm's height error for the brush's memory. Tried with the session's 96 strokes, the practice brushes and the pretend arm (steered, play in the elbow), seeds 10 and 12. The number is `formula_learnable`; under 0.17 means "formula is enough", over 0.25 "go on":

| What gate.py was given | Formula brush (should be under 0.17) | Memory brush (should be over 0.25) |
|---|---|---|
| Perfect arm | 0.03 / 0.03 | 0.16 / 0.21 |
| `cmd`, as gate.py reads it now | **0.40 / 0.52: wrong** | not tried |
| `measured`, encoders miss nothing | 0.05 / 0.08 | 0.14 / 0.22 |
| `measured`, encoders miss 0.2 mm, the same in both copies | **0.20 / 0.28: wrong or unclear** | 0.23 / 0.35 |

- With `cmd`, the script says "go on with the JEPA" for a brush that has no memory.
- With `measured` it is right about that brush, but only while the encoders miss less than about 0.2 mm.
- The memory brush is no longer found with certainty, even on a perfect arm: bristles have to be pressed in and lifted out along the line, and the lighter ends leave less memory to see. The limits were set on strokes that start at full pressure.
- To do before the session, in gate.py: read `measured`, give the formula one free pressure offset per pair of strokes, and set the limits again on tapered strokes with height error. Two seeds are too few to set anything.

### Choices

- **Pressure to depth:** depth = pressure x `deep` (setup.json, 3 mm). The first and last points of a stroke are always at pressure 0.
- **Taper:** at most 0.5 mm deeper per mm of travel going in, 1 mm higher per mm coming out, and at most 0.3 of full pressure where a line turns back on itself. Never pressed while standing still. On real sketch strokes with random pressure this costs 0.06 on average and up to 0.55 on short ones, on the session's strokes 0.10 and up to 0.21: **a stroke under about 10 mm cannot be heavy.** The slopes are my judgement, not measured.
- **Floor for a brush: 2 mm under the deepest press** (5 mm for a 3 mm press; the marker keeps 6 mm). Goals wander at most 1.5 mm down from steering and 0.5 mm from rounding. The tip can be another 3 mm lower than its goal (1 mm from judging first touch, 2 mm of play), so the soft part must be longer than the floor plus 3 mm: 9 mm for a 3 mm press. Shorter tips are refused. A stroke also stops when the encoders see the brush below the floor.
- **Deepest press: I would choose 5 mm** with a brush that has 12 mm or more of soft bristle, after a first session at 3 mm. `page.py --deep 0.5 --save`.
- **The elbow stands still while a brush stroke is drawn;** shoulder and wrist do the work. The pen's angle then drifts by up to 3 deg in the session's strokes; strokes that would drift more than 9.5 deg are refused.
- **Stop 2 mm above the paper for 0.6 s** before touching, so that the steering has settled.

### Session layout

- 24 blocks A B A B, 8 sheets, blocks in a fixed random order (no sheet all of one kind, each kind spread over rows and time).
- **One block fills one row of 4 cells.** Height error depends on the distance from the arm. In the simple model with goals only, cells one row apart differ by 0.6-0.7 mm and first to last row by 1.2-1.4 mm; cells in one row by 0.2-0.5 mm. Steered: 0.15-0.4, 0.15-0.6 and 0.1-0.4 mm. Both A's and both B's are two cells apart, so position weighs the same on both.
- Pressures are asked for as in `brush.session()`. A first version asked for 0 at both ends, so that the command would be true; `gate.py` then no longer saw the practice brush's memory (0.08 instead of 0.27 on seed 10, no height error), because the middle of each stroke got too light.
- 11 s from the end of one stroke to the start of the next, 30 s after priming, 12 mm/s. Late starts are logged, not hidden.

### Tried and changed

- **First version kept the pen's angle fixed.** The elbow, with the most play, then turned back whenever pressure eased: 2.3-3.8 mm rms in the first model. Keeping it still brought that to 0.4-0.8 mm in the two elbow fits.
- **Correcting each joint by its own error** ran into its limit at the elbow and left the pen up to 5 mm off. It now corrects the tip, and leaves the elbow alone.
- **Straight down to the paper** left 0.5 mm of error at the start of each stroke: hence the stop at 2 mm.
- **Shoulder play with goals only** drove the pretend brush past 5 mm; the encoder stop caught it at 5.2 mm.

### Not known until the arm moves

- Whether the steering is steady on the real arm. It was tuned on made-up servos. `--no-hold` switches it off.
- Real height error. Step B6 of `SESSION.md` measures it in 2 minutes without ink: go on only at 0.5 mm rms or less.
- How wide this brush paints per mm of press, whether bristles recover between strokes, and whether 11 s is long enough or too long for its ink.
- Bending of the printed parts under the brush. The encoders cannot see it.

## 23 Dec, late evening: faults found by the second session, and the fixes (pretend arm only)

`check.py faults` holds all of them (20 cases). On the version before (f540faa) it fails.

| Fault | Before | Now |
|---|---|---|
| One wrong position reading | shoulder +15 deg once: goal 78 mm under the paper, pen pushed 70 mm "into" the table | read twice more, middle value taken: nothing changes |
| A reading that stays wrong | the same | stops; the joint is not aimed at a place that lowers the pen; lift |
| No answer from the motors in a stroke | the program ended with the pen 2 mm in the paper | lift without readings; says so if the arm is really gone |
| Ctrl+C twice | second one cut the lift off | counts once |
| Ctrl+C while folding | first goal 121 deg from where the arm was | holds, sends nothing |
| The loop pauses 1 s | caught up at 97-133 deg/s | goes on at the planned speed (45 at most) |
| A goal far away or not a number | sent | refused above 3 deg a step |
| New grip, old paper height | pressed 7 mm | `grip` and `release` forget pen length and paper height, on disk |
| Failed `grip`, or "no" to `park` | arm rose 2 cm with hands at the jaws | does not move |
| Something 20 mm high on the page | 16 mm pushed in | 9-11 mm: stops when the encoders see the tip 8 mm high (12 mm in a line) |

- *First try:* 8 mm in a line too. With a loose elbow it stopped 8 of 33 good strokes, so 12 mm there; then 0 of 33.
- If the play sits in the shoulder, 12 of 33 marker strokes still stop on the load, as before. Only the arm can tell.
- so101_core/park.py (shared by all projects) and geometry_dash/arm.py have the pattern of the first fault. Here they
  are wrapped (`checked_arm`), the files are not changed, so the other projects still have it. Never seen on this arm.
- Second round of the review: a reading that stays wrong moved one joint's goal by up to 45 deg (now 15 at most); the
  time between strokes was wrong after a pause outside the line (now taken from the clock); `touch` threw away five good
  points when the elbow hung 5 deg (now checked at each point, limit 3 cm).
- *One of my lock tests proved nothing* (run from the wrong folder, it failed on a missing file). Repeated: refused.

