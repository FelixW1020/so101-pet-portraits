# Notebook: pet portraits

Every approach tried, including the ones that failed, and what replaced them.

## Where things stand (23 Dec 2026)
- Simulator works (`sim.py`).
- **JEPA not working yet:** the first real run lost to "the stroke lands exactly as commanded".
  A new encoder is being tested (below).
- Artist code works in a smoke test (`docs/notes_artist.md`); not trained for real.
- Helper agents are writing the planner with the learning test, and the arm code (dry run only).
- Not started: anything on the real arm, any GPU rental, any GitHub repo. Each needs Felix's go-ahead.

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

## Not yet verified
- That the simulator's errors resemble the real arm's.
- That 32 strokes per portrait are enough to learn from.
