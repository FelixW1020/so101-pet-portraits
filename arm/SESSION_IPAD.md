# First iPad session

About 25 min. Left and right are the ARM'S. `GO` stands for `--i-may-move-the-arm`, typed only after Felix says yes to moving.
Ctrl+C at any time: the pen lifts 2 cm and the arm holds. Last resort and the way back: see `SESSION.md`.

**What worked on 24 Dec** (differs from the table below): pencil at 50 deg (`tilt` in setup.json), middle of the page about 29 cm out, `stiff.py 32 GO` in the photo pose before
step 6, and in steps 8 and 9 `--press 0.45 --no-hold --speed 36`. At the end `stiff.py 16 GO`. Watch the elbow: 57 C after an hour, it stops at 62.

**Better since 26 Dec:** pencil at 61 deg with the page's middle 26.5 cm out, and `draw.py paper FILE --ipad --steady --no-hold --speed 36`. After a new grip: draw once, then `steady.py learn out/RUN`.

**Before**
- Open the page in Safari and leave its bars showing. There is no full screen: Safari would leave it at a quick stroke of the arm.
- iPad flat on the table, long side across the arm's front, the edge marked with triangles nearest the arm. The middle of the screen 26.5 cm in front of the arm's turning axis. Something non-slip under it.
- **Auto-Lock off** (Settings, Display & Brightness, Auto-Lock, Never): the page cannot keep the screen on by itself. Brightness about half (a bright screen blinds the camera). The page open on the iPad only, not on the Mac as well. Hand and sleeve off the glass while the arm draws.
- `cd ~/so101/projects/pet_portraits/arm; source ~/so101/config.sh`

| # | Command | What happens | By hand |
|---|---|---|---|
| 1 | `node ../ipad/server.js` in its own window | Serves the page | On the iPad open `http://<Mac's address>:8766`. Measure the 100 mm bar with a ruler: if it is not 100, add `?pxmm=` (5.197 x 100 / your number) to the address |
| 2 | `$PY ipad.py watch` | Prints strokes | Draw with a finger, then with the stylus. Does each stroke arrive in one piece? Then Ctrl+C |
| 3 | `$PY rig.py handoff GO`, `release GO`, lay the stylus in, `grip GO` | As with the marker | Tape round jaws and stylus |
| 4-5 | **Instead of steps 4 and 5:** `$PY byhand.py GO` | Four motors go loose after a countdown on the iPad; the jaws and the roll keep holding. Eight rings appear on the iPad | Hold the arm with both hands BEFORE it starts. Put the stylus on each ring, hold still for a second, lift. Then go on with step 6 |
| 4 | `$PY page.py --ipad --pen 9.0 --save` | Saves the iPad placement | Measure closed fingertips to stylus tip, type it in place of 9.0 |
| 5 | `$PY rig.py photo-pose GO`, then `$PY ipad.py look --save --i-may-use-the-camera` | Finds the iPad by its six tags, says how to shift it | Shift it as told, repeat until "It lies well" |
| 6 | `$PY rig.py touch --ipad GO` | Taps five points, then the first one again to see whether anything slid. Until the first tap it waits for Enter at each 0.5 mm; after that the iPad stops it. It stops and lifts by itself if the iPad stays silent for 5 s | First point: watch from the side. Stop with `q` if the tip presses and the iPad says nothing |
| 7 | `$PY draw.py air circle --ipad GO` | A circle 3 cm above the glass | Smooth? Nothing in the way? |
| 8 | `$PY draw.py paper circle --ipad --press 0.1 GO`, then without `--press`, then `square` | 4 strokes each | First circle: watch the tip from the side. If it bends more than about 4 mm or the iPad shifts, Ctrl+C. Gaps at reversals = a loose joint: carry on, that is data |
| 9 | `$PY draw.py paper ../data/ipad_dog.npy --ipad GO` | The dog, 32 strokes, about 5 min | Watch |
| 10 | `handoff GO`, `release GO`, stylus out, `park GO` | Folds | |

Do not turn the iPad or zoom the page after step 6: the page would move on the glass (the arm then refuses to draw).
If the iPad gets pushed: step 5 again. For three hours after step 6 the tags alone give its exact place, as long as the CAMERA stays where it is.
Tilting the camera or moving it back is noticed; walking it round the iPad is not. If in doubt, repeat step 6.
Every run leaves the true strokes as `*.strokes.json` in its folder in `out/`, and all of them in `../runs/ipad/strokes.jsonl`.

**The page** has Eraser, Undo, Erase all and Sketches between the lower tags. They are locked while the arm draws. The arm does not start while the eraser is on or the sketches are open.
Every sketch is saved by itself in `../runs/ipad/sketches/` (.json with every step, .svg) and can be replayed at `http://<Mac's address>:8766/gallery`, on the Mac too. That page does not count as a second drawing page.
