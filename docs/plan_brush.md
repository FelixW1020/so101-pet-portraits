> The brush-pen plan, on hold since 24 December 2026. The project now goes from speech to a drawing: see `speech/`.

# Pet portraits: an SO-101 that learns to paint with a brush pen

**The idea:** give it a photo of any pet and the arm paints that pet with a brush pen. It learns how the brush behaves from its own paintings. No teleop and no drawing demos.

**The claim to prove:** paintings keep improving because the world model learns the brush, beyond what a formula or a small brush network learns from the same strokes. This only holds if a real brush remembers earlier strokes, so that is tested first.

**Why a brush:** with a marker, a 14-number calibration beat the JEPA in simulation (0.38 against 0.60 mm). A brush mark also depends on pressure, direction, how the last stroke left the bristles, and how much ink is left.

## Now first: drawing on the iPad (Felix, 23 Dec, late evening)
Paper, brush, shopping and printing are on hold. The steps further down stay as they are for when you go back to the brush.
1. **Page and arm code:** done, in simulation only. The iPad shows tags for the camera and records every stroke.
2. **First session,** about 25 min: find the iPad by its tags, tap five points, circle, square, one dog sketch. Guide: `arm/SESSION_IPAD.md`.
3. **Calibrate the arm** from the strokes the iPad recorded, then draw the same dog again and compare.
4. **JEPA against the calibration on the real arm,** from a few hundred real strokes. In simulation the calibration won.
5. **Artist** trained (needs a GPU), then any pet photo becomes a drawing on the iPad.

**What this gives up:** glass has no ink and no bristles, so a brush JEPA has nothing to learn there.

## How it works
1. **Artist:** photo in, about 32 strokes out, now with a pressure for each point (thin whiskers, thick outlines).
2. **Calibration:** 14 numbers fix where the arm puts the tip. Learned from the first sheet.
3. **Brush JEPA:** page now + commanded stroke + the last few strokes -> embedding of the page afterwards. The history is how it can know the state of the bristles and ink.
4. **Planner:** adjusts path and pressure so the imagined page matches the target.

## Steps, each with a check before the next
1. **Arm code with brush pressure,** dry run. Done and reviewed by a second session; its fault tests pass.
2. **Analysis script with the decision rule fixed in advance.** Done; two earlier versions failed on made-up data.
3. **First arm session:** marker (circle, square, 25 scribbles), then 96 brush strokes on 8 sheets: the same two strokes again and again, after a light stroke and after a heavy one, on the same spots.
4. **Decision from the real strokes.** If the two groups differ beyond chance and by at least 0.15 mm of line width, the brush remembers: go on with the JEPA. If not, a formula is enough, and I say so before any GPU money is spent. If unclear, paint the 96 strokes once more. On 48 made-up brushes painted by the simulated arm: no false "go on" in 24, and 19 of 24 found.
5. **Rivals first:** the formula, and a small brush network in the style of CMU's FRIDA, both fitted to the same strokes.
6. **Brush JEPA:** pretrain on simulated brush strokes, fine-tune on real ones. The simulator is only for practice; every claim comes from real strokes.
7. **Artist:** train on ControlSketch, then add pressure.
8. **Ten real paintings,** learning after each one. Then repaint 3 of the first pets with the updated JEPA, the never-updated JEPA, the formula and the small network.

**Scoring:** painted area and line position against the target, plus people matching paintings to the right pet among four of the same kind.

## I ask before
- Moving the arm or opening the camera (step 3 onwards).
- Renting a GPU (steps 6 and 7).
- ~~Creating a GitHub repo.~~ Done 24 Dec at your request, public.

## What you need for step 3 of the brush version (on hold)
- A brush pen with real bristles, 12 mm or more of soft tip, black ink (felt brush tips are too short), plus a 1 mm marker.
- Thicker paper that does not curl when wet, `arm/sheet.pdf` printed at 100%, tape, cardboard strips.
- The scene camera raised so it looks down at 60 degrees or steeper.
