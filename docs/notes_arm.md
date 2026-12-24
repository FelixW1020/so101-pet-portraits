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
