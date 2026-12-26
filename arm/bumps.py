"""How bumpy is the ink? Compares each line the iPad received with its own smooth course. Only measures: nothing is changed or hidden.

    $PY bumps.py out/RUN [out/RUN ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
REACH, SHARE, STEP = 14.0, 0.35, 0.4      # mm of ink on each side that a place is compared with, the most of a line's length, mm between places


def course(p):
    """p (N, 2) mm along one line -> its smooth course: at each place a parabola fitted to the ink around it"""
    p = np.asarray(p, float); p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > .02]]
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if len(p) < 4 or u[-1] < 3:
        return p
    x = np.linspace(0, u[-1], max(8, int(u[-1] / STEP)) + 1); q = np.stack([np.interp(x, u, p[:, j]) for j in (0, 1)], 1); r = min(REACH, SHARE * u[-1]); out = []
    for c in x:
        w = np.clip(1 - (np.abs(x - c) / r) ** 3, 0, 1) ** 3; A = np.c_[np.ones(len(x)), x - c, (x - c) ** 2]
        out.append(np.linalg.solve((A * w[:, None]).T @ A + 1e-9 * np.eye(3), (A * w[:, None]).T @ q)[0])
    return np.array(out)


def near(a, b):
    """mm from each point of a to the nearest of b"""
    from scipy.spatial import cKDTree
    return cKDTree(b).query(a)[0]


def line(ink, want):
    """ink: the pieces of one line, (N, 2) mm each; want (M, 2) mm: the line asked for. -> dict: bumps (mm RMS), off (mm RMS off its line, after the
    line's own shift is taken out, and with it), extra (mm of ink beyond the line's length), stray (mm of ink over 4 mm from the line), missing (share of the line without ink within 3 mm)"""
    long = lambda p: float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()); ink = [np.asarray(p, float) for p in ink if len(p) > 1]
    if not ink or max(map(long, ink)) < 3:
        return dict(bumps=np.nan, shape=np.nan, off=np.nan, extra=np.nan, stray=0.0, missing=1.0)
    main = max(ink, key=long); fine = lambda p: np.c_[tuple(np.interp(np.arange(0, long(p), .2), np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))], p[:, j]) for j in (0, 1))]
    a = np.concatenate([fine(p) for p in ink]); d = near(a, want); good = a[d < 4]; shift = np.zeros(2)
    for _ in range(20):
        if len(good):
            from scipy.spatial import cKDTree
            shift += (want[cKDTree(want).query(good + shift)[1]] - good - shift).mean(0)
    return dict(bumps=float(np.sqrt((near(fine(main), course(main)) ** 2).mean())), shape=float(np.sqrt((near(good + shift, want) ** 2).mean())) if len(good) else np.nan,
                off=float(np.sqrt((d ** 2).mean())), extra=sum(map(long, ink)) - long(want), stray=float((d > 4).sum() * .2), missing=float((near(want, a) > 3).mean()))


def table(run):
    """-> one dict per line of a recorded drawing"""
    import draw
    run = Path(run); out, had = [], 0
    for n, a in enumerate(json.loads((run / "log.json").read_text())["strokes"], 1):
        f = run / f"{n:02d}_stroke.strokes.json"
        if f.exists():
            k = json.loads(f.read_text()); new, had = k[had:], len(k); out.append(line([np.array([p[:2] for p in s], float) * 120 for s in new], draw.bezier(np.array(a["command"], float)[:, :2], 300) * 120) | dict(pieces=len(new)))
    return out


def say(name, rows):
    m = lambda k: np.nanmean([r[k] for r in rows])
    return f"{name:16s} {len(rows):3d} lines | bumps {m('bumps'):.2f} mm | off its line {m('off'):.2f}, shape alone {m('shape'):.2f} | extra ink {m('extra'):4.1f} mm a line | stray {np.sum([r['stray'] for r in rows]):3.0f} mm | missing {m('missing') * 100:2.0f} % | pieces {m('pieces'):.1f}"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for r in sys.argv[1:]:
        print(say(Path(r).name, table(r)))
