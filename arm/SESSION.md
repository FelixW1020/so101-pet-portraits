# First drawing session: circle, square, 25 scribbles

Left and right are the ARM'S: stand behind the arm, looking the way it looks. The camera sees them swapped.
`GO` below stands for `--i-may-move-the-arm`. It is only typed after Felix says yes to moving.
Ctrl+C stops at any time: the pen lifts 2 cm and the arm holds. Last resort: unplug the 12 V supply, and catch the arm.

**Before**
- Print `sheet.pdf` four times, 100 %, landscape. Measure the "100 mm" bar with a ruler. If it is not 100, add `--bar 95.7` (your number) to the drawing commands. The last printer came out 4 % small, which puts the drawing 2-4 mm off.
- Clear the table 40 cm in front of the arm and 20 cm to each side. The two cardboard boxes go further out.
- Marker with a 1 mm felt tip, tape, two strips of cardboard, a strip of thin paper.
- `cd ~/so101/projects/pet_portraits/arm; source ~/so101/config.sh`

| # | Command | The arm does | You do by hand |
|---|---|---|---|
| 1 | `$PY rig.py handoff GO`, then `$PY rig.py release GO` | Unfolds, holds the jaws level, 16 cm up, pointing at the camera; opens them | Stand clear until it stops. Lay the marker (cap on) along the jaws, writing end towards the camera |
| 2 | `$PY rig.py grip GO` | Closes until it meets the marker | Hold the marker while it closes. Tape round jaws and marker, plus a ring of tape on the marker just in front of the jaws, so pressing cannot push it back |
| 3 | `$PY page.py --search --pen 8.7 --save` | Nothing | Cap off. Measure from the end of the closed fingertips to the writing tip and type that number in place of 8.7. If you can, mount it 6 cm out: the pen then stands more upright |
| 4 | `$PY rig.py photo-pose GO` | Lifts the marker up, clear of the page | Lay a sheet down, the edge marked TOP nearest the arm, at the distance step 3 printed |
| 5 | `$PY rig.py point P1 GO`, then `P2` | Holds the tip 1 cm above where a cross belongs: P1 on the arm's right, P2 on its left | Slide the sheet until the cross is under the tip. Do P1, P2, then P1 again. Tape the sheet flat on all four sides. Tape the cardboard strips against two edges, so the next sheet lands in the same place |
| 6 | `$PY rig.py photo-pose GO`, then `$PY photo.py take out/look.png --i-may-use-the-camera` | Gets out of the way | Aim the camera until it reports 10 tags, looking down 55-65 degrees if the stand allows. Then `$PY page.py --camera DEG CM --save` with the two numbers it prints |
| 7 | `$PY rig.py touch GO` | Goes above five points in turn, then lowers only when you press Enter, 0.5 mm each time | Hold the thin paper strip under the tip. When it is pinched, type `t`. It leaves five dots: this is the spare sheet |
| 8 | `$PY draw.py air circle GO --no-photo` | Draws a circle 3 cm above the paper, about 40 s | Watch: smooth, and nothing in the way? If not, stop here |
| 9 | `$PY draw.py paper circle GO --first 1` | One quarter arc on the spare sheet, then a photo | Look: ink all along it? No ink: add `--press 0.3` (at most 0.5) from now on. Fat, wet or bent tip: `--press 0.1` |
| 10 | (none) | Holds | Change to a clean sheet against the strips, tape it flat |
| 11 | `$PY draw.py paper circle GO`, then `$PY draw.py paper square GO` | 8 strokes, a photo after each, about 2 min | Keep hands out of the picture and off the table |
| 12 | (none) | Holds | Another clean sheet. Cap the marker if you pause |
| 13 | `$PY draw.py paper scribbles GO` | 25 strokes with photos, about 4 min | Watch the first few. It prints the hottest motor after each stroke and stops at 62 C |
| 14 | `$PY rig.py touch GO` on the spare sheet | As in 7 | As in 7. If the five heights differ by more than 1 mm from step 7, the marker crept in the jaws |
| 15 | `$PY rig.py handoff GO`, then `release GO`, then `park GO` | Level; opens; folds and switches off | Cap on, take the marker out before `park`, and answer `yes` |

**What to keep:** each run's folder in `out/`: `NN.png` (flattened page after stroke NN), `NN.raw.jpg`, and `log.json` (where each joint was told to be and where it was).

**What the shapes tell us:** gaps where the circle's arcs and the square's sides meet = gear play; square not square = sag and reach; the scribbles = data to fit sim.py's 18 numbers to.
