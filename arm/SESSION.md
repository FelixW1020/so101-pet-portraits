# First drawing session

Part 1: marker (circle, square, 25 scribbles; about 45 min with setting up). Part 2: brush pen (96 strokes; about 75 min).

Left and right are the ARM'S: stand behind the arm, looking the way it looks. The camera sees them swapped.
`GO` below stands for `--i-may-move-the-arm`. It is only typed after Felix says yes to moving.
Ctrl+C stops at any time: the pen lifts 2 cm and the arm holds. Pressing it again does not cut the lift short. During `grip`, `release` and `park` it only holds, without lifting.
Last resort: unplug the 12 V supply, and catch the arm. **Way back after that:** take the pen out of the jaws, fold the arm by hand the way `park` leaves it (upper arm back, forearm on top, wrist down), plug the supply in, stand clear, then `handoff`. The pen's length and the paper's height must be measured again.
"THE PEN MAY STILL BE ON THE PAPER" means what it says: look. If it is, hold the arm with one hand, unplug the supply, lift the pen away, and go on as above.

## Part 1: marker

**Before**
- Print `sheet.pdf` four times, 100 %, landscape. Measure the "100 mm" bar with a ruler. If it is not 100, add `--bar 95.7` (your number) to the drawing commands. The last printer came out 4 % small, which puts the drawing 2-4 mm off.
- Clear the table 40 cm in front of the arm and 20 cm to each side. The two cardboard boxes go further out.
- Marker with a 1 mm felt tip, tape, two strips of cardboard, a strip of thin paper.
- `cd ~/so101/projects/pet_portraits/arm; source ~/so101/config.sh`

| # | Command | The arm does | You do by hand |
|---|---|---|---|
| 1 | `$PY rig.py handoff GO`, then `$PY rig.py release GO` | Unfolds, holds the jaws level, 16 cm up, pointing at the camera; opens them | Stand clear until it stops. Lay the marker (cap on) along the jaws, writing end towards the camera |
| 2 | `$PY rig.py grip GO` | Closes until it meets the marker. From here the old length and paper height count as unknown, and drawing on paper is refused until steps 3 and 7 are done | Hold the marker while it closes. Tape round jaws and marker, plus a ring of tape on the marker just in front of the jaws, so pressing cannot push it back |
| 3 | `$PY page.py --search --pen 8.7 --save` | Nothing | Cap off. Measure from the end of the closed fingertips to the writing tip and type that number in place of 8.7. If you can, mount it 6 cm out: the pen then stands more upright |
| 4 | `$PY rig.py photo-pose GO` | Lifts the marker up, clear of the page | Lay a sheet down, the edge marked TOP nearest the arm, at the distance step 3 printed |
| 5 | `$PY rig.py point P1 GO`, then `P2` | Holds the tip 1 cm above where a cross belongs: P1 on the arm's right, P2 on its left | Slide the sheet until the cross is under the tip. Do P1, P2, then P1 again. Tape the sheet flat on all four sides. Tape the cardboard strips against two edges, so the next sheet lands in the same place |
| 6 | `$PY rig.py photo-pose GO`, then `$PY photo.py take out/look.png --i-may-use-the-camera` | Gets out of the way | Aim the camera until it reports 10 tags, looking down 55-65 degrees if the stand allows. Then `$PY page.py --camera DEG CM --save` with the two numbers it prints |
| 7 | `$PY rig.py touch GO` | Goes above five points in turn, then lowers only when you press Enter, 0.5 mm each time | Hold the thin paper strip under the tip. When it is pinched, type `t`. It leaves five dots: this is the spare sheet |
| 8 | `$PY draw.py air circle GO --no-photo` | Draws a circle 3 cm above the paper, about 40 s | Watch: smooth, and nothing in the way? If not, stop here |
| 9 | `$PY draw.py paper circle GO --first 1` | One quarter arc on the spare sheet, then a photo | Look: ink all along it? No ink: add `--press 0.3` (at most 0.5) from now on. Fat, wet or bent tip: `--press 0.1` |
| 10 | `$PY draw.py paper session/marker.npy GO` | Asks for a clean sheet and draws circle and square (8 strokes, about 2 min); asks for the next one and draws 25 scribbles (about 4 min). A photo after each stroke; it prints the hottest motor and stops at 62 C | Change the sheet when asked, against the strips, taped flat, then Enter. Keep hands out of the picture. Cap the marker if you pause. **If it stops with "load on shoulder_lift changed" and nothing is in the way,** the gears have more play than the plan allows for: `photo-pose`, then step 7 again, then this sheet again. If it stops a second time, end the session here and keep the log: it shows which joint is loose |
| 11 | `$PY rig.py touch GO` on the spare sheet | As in 7 | As in 7. If the five heights differ by more than 1 mm from step 7, the marker crept in the jaws: tape it tighter, repeat steps 3 and 7, and draw sheet 2 again (`$PY draw.py paper session/marker.npy --sheet 2 GO`). Mark the old run as bad |
| 12 | `$PY rig.py handoff GO`, then `release GO`, then `park GO` | Level; opens; folds and switches off | Cap on, take the marker out before `park`, and answer `yes` |

**What to keep:** each run's folder in `out/`: a flattened page and a raw picture after every stroke, `log.json` (for every stroke its order, command, planned, sent and measured joint angles, seconds since the last one) and `session.npz` (what the analysis reads).

**What the shapes tell us:** gaps where the circle's arcs and the square's sides meet = gear play; square not square = sag and reach; the scribbles = data to fit sim.py's 18 numbers to.

## Part 2: brush pen

**The brush:** a pen with real bristles, soft for 12 mm or more. Felt "brush pens" (about 6 mm) are too short: the arm's height errors would put the hard holder on the paper, and `page.py` refuses anything under 9 mm.

**Also needed:** 10 printed sheets, 10 pieces of scrap paper about 13 cm square (they must leave the black tags free), number them 1 to 10. Slightly heavy paper (120 g or more): thin paper curls when wet, and the curl changes the height.

**Ink rules, all to make sheet 8 start like sheet 1**
- Brush uncapped only while the arm draws. Cap on whenever you change paper for longer than a minute, and hold the brush while capping, so it does not slip.
- Every sheet starts with the same three priming strokes on scrap paper. The arm draws them and photographs them. Keep the scraps.
- Do not wipe, squeeze or reshape the tip, and do not change the cartridge during the 8 sheets.
- The arm waits so that each stroke starts 11 s after the last one ended, and the first one 30 s after priming. Take longer and it still draws, and writes down the real time.

| # | Command | The arm does | You do by hand |
|---|---|---|---|
| B1 | `$PY rig.py handoff GO`, `release GO` | Level, jaws open | Take the marker out. Lay the brush in, cap on, tip towards the camera |
| B2 | `$PY rig.py grip GO` | Closes | Tape as for the marker. The jaws must hold the hard barrel, not the tip. Draw a pencil mark on the barrel at the jaws: if it moves, the brush slipped |
| B3 | `$PY page.py --pen 9.0 --soft 1.5 --save` | Nothing | Cap off. Measure two things with a ruler: closed fingertips to the end of the tip, and the soft bristles alone. Type them in place of 9.0 and 1.5. This clears the marker's paper heights. If the length is within 1 cm of the marker's, the sheet stays where it is; otherwise do steps 3 to 6 of part 1 again |
| B4 | `$PY rig.py touch GO` (spare sheet) | Five points. Lowers 0.5 mm for each Enter | **No paper strip: bristles bend before they pinch it.** Look from the side at table height. Type `t` at the first dot of ink, not when the tip bends. Too late by 1 mm = a third of the brush's range |
| B5 | `$PY rig.py touch GO` again | The same | If the "goal at ... mm" numbers differ from B4 by more than 0.5 mm at any point, do it a third time and look for a loose brush or a sheet that is not flat |
| B6 | `$PY draw.py air session/brush.npy --sheet 1 GO --no-photo`, then `$PY check.py log out/<that folder>` | 12 strokes 3 cm above the paper, 2 min, no ink | **Read the last line. Go on only if depth is off by 0.5 mm rms or less.** Shaking, humming or "LOOP LATE": Ctrl+C, then try `--no-hold` |
| B7 | `$PY draw.py paper ladder GO` (spare sheet) | Ten lines: five pressures, each twice, shuffled | Sort them by width by eye, then compare with the labels in `log.json`. **If you cannot tell pressure 0.2 from 0.6, stop: the 96 strokes would not answer the question** |
| B8 | `$PY draw.py paper session/brush.npy GO` | For each of 8 sheets: asks for paper, three priming strokes, asks you to take the scrap away, photo, 12 strokes with photos | Per sheet: clean sheet against the strips, taped flat; scrap on top; cap off; Enter. Take the scrap away within 25 s, straight up, without touching the brush; Enter. About 4 min of watching |
| B9 | `$PY rig.py touch GO` (spare sheet) after sheets 4 and 8 | As in B4 | Compare with B5. More than 0.5 mm different: the brush slipped or its tip changed shape. Write it down; the strokes are still usable if the difference is even |
| B10 | `$PY session_strokes.py --join out/<run> out/<run>` | Nothing | Name all runs, oldest first. It writes `session/session.npz` and says which sheets are missing. Then `$PY ../memory_test.py --session session/session.npz` gives the answer: go on with the JEPA, no, or unclear |
| B11 | `handoff`, `release`, `park` as in part 1 | Folds | Cap on first |

**Stopping after a sheet:** type `stop` instead of Enter when it asks for the next sheet. It prints the numbers that are left.
- *Up to about 10 min:* cap on, leave the arm holding. Go on with `$PY draw.py paper session/brush.npy --sheet 5 6 7 8 GO` (the numbers left).
- *Longer, or motors above 50 C:* cap on, `handoff`, `release`, `park`. Store the brush lying flat, capped. To go on: B1 to B5 again (put the pencil mark back at the jaws), then draw three extra priming strokes with `$PY draw.py paper prime GO` on scrap, because ink settles while the brush lies still, then B8 with the sheets left.
- Compare the new priming photo (`sheetN_priming.png`) with the first one. If the strokes are clearly paler or thinner, prime again until they match. If three more do not help, the cartridge is running out: finish here, and do not mix in a new one.
- *A stop in the middle of a sheet:* draw that whole sheet again on clean paper. `--join` takes the later one.

**Time**

| Step | Minutes | Person needed |
|---|---|---|
| B1-B3 swap and measure | 5 | all the time |
| B4-B5 touch twice | 8 | all the time |
| B6 in the air, B7 ladder | 6 | watch, judge |
| B8, 8 sheets: 3.9 min of arm and 1.5 min of paper each | 43 | paper change and scrap paper per sheet (2 min); within reach of the power supply the rest |
| B9-B11 | 8 | all the time |
| **Together** | **about 75** | nobody can leave the room; about 40 min of hands-on work |

These are planned times: the arm's from the code, the person's guessed.
