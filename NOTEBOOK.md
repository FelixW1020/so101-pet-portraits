# Notebook: pet portraits

Every approach tried, including the ones that failed, and what replaced them.

## Where things stand (23 Dec 2026)
- Simulator works (`sim.py`). First JEPA training on the Mac is under way.
- Two helper agents are writing the artist (`artist/`) and the planner with the learning test.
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

## Not yet verified
- That the simulator's errors resemble the real arm's.
- That 32 strokes per portrait are enough to learn from.
