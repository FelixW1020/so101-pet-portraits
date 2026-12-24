"""The strokes of the first real session.

    $PY session_strokes.py                          # write session/{marker,brush}.{npy,json} and brush.png
    $PY session_strokes.py --join out/A out/B       # one session.npz from several runs (a sheet drawn again wins)

Marker: circle and square on sheet 1, 25 scribbles on sheet 2, as before.

Brush: the 96 strokes of ../memory_test.py, which says why they are what they are: two test strokes, each painted 24
times, after the same light or the same heavy stroke. 8 sheets of 3 rows; sheets 1 and 2 are a pair with the
same strokes on the same spots in swapped order, and so on.
Pressures are what is asked for. The arm presses in and out while moving (draw.press_profile), so the first and
last millimetres are lighter; that is the same every time a stroke is painted. (Until 23 Dec the brush part was 24
blocks A B A B for gate.py: in git, 62802fb.)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import draw  # noqa: E402
from page import SIZE, Setup  # noqa: E402

MM = 1 / (SIZE * 10)
OUT = HERE / "session"
SPEED = 12.0


def far(a, b):
    """Least distance (mm) between the middles of two strokes."""
    p, q = draw.bezier(a[:, :2], 60), draw.bezier(b[:, :2], 60)
    return np.sqrt(((p[:, None] - q[None]) ** 2).sum(-1)).min() / MM


def brush_session(seed=0):
    import torch
    import memory_test as M
    cmd, label, sheet = M.design(torch.Generator().manual_seed(seed))
    info = []
    for k, l in enumerate(label):
        name, shape, _, block = M.parts(l)
        info.append(dict(label=l, sheet=int(sheet[k]) + 1, block=block, shape=shape, kind=dict(S="test", L="light", H="heavy")[name], row=k % 12 // 4, col=k % 4))
    return cmd.numpy().astype(float), info


def describe(cmd, info):
    before = None
    for i, (c, m) in enumerate(zip(cmd, info)):
        p = draw.bezier(c, 400)
        d = np.diff(p[:, :2], axis=0) / MM
        way = np.degrees(np.arctan2(*(p[-1, :2] - p[0, :2])[::-1])) % 360
        m.update(order=i, speed_mm_s=SPEED, length_mm=round(float(np.linalg.norm(d, axis=1).sum()), 1), direction_deg=round(float(way)))
        if c.shape[1] == 3:
            m.update(peak_pressure=round(float(p[:, 2].max()), 2), after=before["label"] if before and before["sheet"] == m["sheet"] else "priming")
        before = m
    return info


def picture(cmd, info, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 4, figsize=(20, 10.6))
    for k, a in enumerate(ax.ravel()):
        a.set(xlim=(0, 120), ylim=(120, 0), aspect="equal", title=f"sheet {k + 1}" + (" (drawn 1 + 4 x pressure mm wide)" if k == 0 else ""))
        for i, (c, m) in enumerate(zip(cmd, info)):
            if m["sheet"] != k + 1:
                continue
            p = draw.bezier(c, 60); q = p[:, :2] / MM
            for j in range(59):
                a.plot(*q[j:j + 2].T, color={"heavy": "tab:red", "light": "tab:blue"}.get(m["kind"], "0.35"), lw=(1 + 4 * p[j, 2]) * 2.6, solid_capstyle="round")
            a.plot(*q[0], "ko", ms=3); a.text(*(q[0] + [0, -3]), f"{i % 12 + 1}  {m['label']}", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def write():
    s = Setup.load()
    OUT.mkdir(exist_ok=True)
    mk = np.concatenate([draw.circle(), draw.square(), draw.scribbles()])
    lab = [dict(label=f"{n}{k}", sheet=sh, kind=n) for n, sh, count in (("circle", 1, 4), ("square", 1, 4), ("scribble", 2, 25)) for k in range(count)]
    br, info = brush_session()
    plans = [draw.plan(c, s, speed=SPEED) for c in br]
    T = lambda t, name: list(t.phase).index(name) / draw.RATE
    need = max(T(t, "draw") for t in plans) + max(len(t.phase) / draw.RATE - T(t, "up") for t in plans)
    gap = float(np.ceil(need + 2.8 + 1.5))                 # 2.8: rig.SPARE and settling; 1.5 because paths get longer once the sag is known
    np.save(OUT / "marker.npy", mk); np.save(OUT / "brush.npy", br)
    (OUT / "marker.json").write_text(json.dumps(dict(strokes=describe(mk, lab)), indent=1))
    (OUT / "brush.json").write_text(json.dumps(dict(gap_s=gap, strokes=describe(br, info)), indent=1))
    picture(br, info, OUT / "brush.png")
    n, sheets = len(br), info[-1]["sheet"]
    close = min(far(br[i], br[j]) for i in range(n) for j in range(i) if info[i]["sheet"] == info[j]["sheet"])
    print(f"marker: {len(mk)} strokes on 2 sheets. brush: {len(br)} strokes on {sheets} sheets, {gap:.0f} s from each stroke to the next (needs {need:.1f} s without the photo).")
    print(f"nearest two strokes of a sheet: {close:.1f} mm between their middles; mean pressure asked {np.mean([draw.bezier(c)[:, 2].mean() for c in br]):.2f}, planned {np.mean([t.stats['mean_pressure'] for t in plans]):.2f}")
    one = (12 * (gap + np.mean([t.stats["draw_seconds"] for t in plans]))) / 60 + (3 * (gap + 4) + 30) / 60
    print(f"time: {one:.1f} min a sheet for the arm (12 strokes, 3 priming strokes, 30 s to take the scrap paper away), {sheets * one:.0f} min in all; "
          f"with 1.5 min of paper changing each, {sheets * (one + 1.5):.0f} min")


def join(runs, path):
    """Later runs replace strokes of the same label; the order is the session's. memory_test.py leaves out what
    has lost its twin."""
    got = {}
    for r in runs:
        z = np.load(Path(r) / "session.npz", allow_pickle=False)
        for i, l in enumerate(z["label"]):
            got[str(l)] = (int(z["sheet"][i]), len(got), {k: z[k][i] for k in z.files})
    order = [m["label"] for m in json.loads((OUT / "brush.json").read_text())["strokes"]]
    have = [l for l in order if l in got]
    if not have:
        raise SystemExit("none of the session's strokes are in these runs")
    np.savez(path, **{k: np.array([got[l][2][k] for l in have]) for k in got[have[0]][2]})
    print(f"{len(have)} of {len(order)} strokes in {path}" + ("" if len(have) == len(order) else f"; sheets still to draw: {sorted({m['sheet'] for m in json.loads((OUT / 'brush.json').read_text())['strokes'] if m['label'] not in have})}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--join", nargs="+", metavar="RUN", help="folders of draw.py runs, oldest first")
    ap.add_argument("--to", default=str(OUT / "session.npz"))
    a = ap.parse_args()
    join(a.join, a.to) if a.join else write()
