"""The strokes of the first real session.

    $PY session_strokes.py                          # write session/{marker,brush}.{npy,json} and brush.png
    $PY session_strokes.py --join out/A out/B       # one session.npz from several runs (a sheet drawn again wins)

Marker: circle and square on sheet 1, 25 scribbles on sheet 2, as before.

Brush: 96 strokes, every one twice, after brush.py's session(gen, blocks=24): 24 blocks drawn A B A B, 3 blocks
a sheet, 8 sheets, labels like "B7.2" (block 7, second copy). Both B's follow the same A, so their difference is chance; the two A's follow
different strokes, so anything beyond chance is memory. A is heavy, varied, long for block 0, 1, 2 and so on; B is varied. The blocks come
in a fixed random order, so that ink or a brush slipping in the jaws does not line up with the kind of stroke.
Four things differ from brush.py, and why:
  - A block fills one row of a sheet, in the order A1 B1 A2 B2 (every other row from the far end). The arm's
    pen height depends on the distance from the arm, which is the same along a row. The two A's and the two
    B's are both two cells apart, so what is left of position weighs the same on chance and on memory.
  - Pressures are asked for as in brush.py, but the arm presses in and out while moving (draw.press_profile), so
    the first 6 mm and last 3 mm of a full-pressure stroke are lighter than `cmd` says. The analysis has to use
    `measured` or `planned` in session.npz. (Asking for 0 at both ends would make cmd true, but the middle of the
    strokes then gets so light that gate.py no longer saw the practice brush's memory: 0.08 instead of 0.27.)
  - Lengths and directions are spread evenly instead of drawn at random.
  - No stroke is squeezed at the page's edge: both copies have exactly the same shape.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import draw  # noqa: E402
from page import SIZE, Setup  # noqa: E402

MM = 1 / (SIZE * 10)
OUT = HERE / "session"
EDGE, CLEAR = 6.0, 8.0         # mm from the page's edge and between the middles of two strokes: room for marks 5 mm
#                                wide that the arm puts 3 mm off
KINDS = ("heavy", "varied", "long")
SPEED = 12.0


def shape(kind, length, angle, rng):
    """A stroke around (0, 0): bends and pressures as in brush.py."""
    b = rng.uniform(-1.1, 1.1, 2)
    u = angle + np.array([0, b[0], b[0] + b[1]])
    xy = np.r_[np.zeros((1, 2)), np.cumsum(np.stack([np.cos(u), np.sin(u)], 1) * length * MM / 3, 0)]
    p = draw.bezier(xy, 200)
    xy = xy - (p.min(0) + p.max(0)) / 2
    lo, hi = {"heavy": (0.85, 1.0), "long": (0.5, 0.8)}.get(kind, (0.0, 1.0))
    return np.c_[xy, rng.uniform(lo, hi, 4)]


def far(a, b):
    """Least distance (mm) between the middles of two strokes."""
    p, q = draw.bezier(a[:, :2], 60), draw.bezier(b[:, :2], 60)
    return np.sqrt(((p[:, None] - q[None]) ** 2).sum(-1)).min() / MM


def order_of(blocks, rng):
    """Random order of the blocks over the sheets, drawn again until no kind of A sits early, late or in one row
    more than the others: mean place within 1.5 blocks of the middle, 2 or 3 visits to each row for 8 blocks, no sheet all of one kind."""
    kind = np.arange(blocks) % 3
    while True:
        o = rng.permutation(blocks)
        place = np.argsort(o)
        rows = np.array([[np.sum(kind[o[r::3]] == k) for r in range(3)] for k in range(3)])
        if all(abs(place[kind == k].mean() - (blocks - 1) / 2) < 1.5 for k in range(3)) and np.ptp(rows) <= 1 \
                and all(len(set(kind[o[i:i + 3]])) > 1 for i in range(0, blocks, 3)):
            return o


def brush_session(blocks=24, seed=0):
    rng = np.random.default_rng(seed)
    cols = (np.arange(4) + 0.5) / 4 * (1 - 2 * EDGE * MM) + EDGE * MM
    rows = (np.arange(3) + 0.5) / 3 * (1 - 2 * EDGE * MM) + EDGE * MM
    even = lambda n: (rng.permutation(n) + rng.uniform(0, 1)) * 2 * np.pi / n           # n directions, evenly apart
    each = blocks // 3
    b_dir, b_len = even(blocks), rng.permutation(np.linspace(10, 30, blocks))
    a_dir = {k: even(each) for k in KINDS}
    a_len = {"heavy": [26] * each, "long": [30] * each, "varied": list(rng.permutation(np.linspace(10, 30, each)))}
    order, cmd, info = order_of(blocks, rng), [], []
    for sheet in range(blocks // 3):
        for attempt in range(20000):
            placed = []
            for row, block in enumerate(order[3 * sheet:3 * sheet + 3]):
                kind, nth = KINDS[block % 3], block // 3
                A = shape(kind, a_len[kind][nth], a_dir[kind][nth], rng)
                B = shape("varied", b_len[block], b_dir[block], rng)
                for turn, (name, c, copy) in enumerate((("A", A, 1), ("B", B, 1), ("A", A, 2), ("B", B, 2))):
                    col = turn if (row + sheet) % 2 == 0 else 3 - turn
                    k = c.copy(); k[:, :2] += (cols[col], rows[row])
                    placed.append((k, dict(label=f"{name}{block}.{copy}", sheet=sheet + 1, block=int(block), copy=copy, kind=kind if name == "A" else "varied", row=row, col=col)))
            p = np.concatenate([draw.bezier(k[:, :2], 60) for k, _ in placed])
            if p.min() < EDGE * MM or p.max() > 1 - EDGE * MM:
                continue
            if min(far(placed[i][0], placed[j][0]) for i in range(12) for j in range(i)) >= CLEAR:
                break
        else:
            raise SystemExit("no room: make the strokes shorter or CLEAR smaller")
        cmd += [k for k, _ in placed]; info += [m for _, m in placed]
    return np.array(cmd), info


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
                a.plot(*q[j:j + 2].T, color={"heavy": "tab:red", "long": "tab:blue"}.get(m["kind"], "0.35"), lw=(1 + 4 * p[j, 2]) * 2.6, solid_capstyle="round")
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
    print(f"nearest two strokes of a sheet: {close:.1f} mm between their middles; mean pressure asked {np.mean([draw.bezier(c)[:, 2].mean() for c in br]):.2f}, planned {np.mean([t.stats['mean_pressure'] for t in plans]):.2f}; "
          f"order of the A's: " + " ".join(m["kind"][0] for m in info[::4]))
    one = (12 * (gap + np.mean([t.stats["draw_seconds"] for t in plans]))) / 60 + (3 * (gap + 4) + 30) / 60
    print(f"time: {one:.1f} min a sheet for the arm (12 strokes, 3 priming strokes, 30 s to take the scrap paper away), {sheets * one:.0f} min in all; "
          f"with 1.5 min of paper changing each, {sheets * (one + 1.5):.0f} min")


def join(runs, path):
    """Later runs replace strokes of the same label; the order is the session's. Blocks that miss a stroke are
    left out, because gate.py needs both copies."""
    got = {}
    for r in runs:
        z = np.load(Path(r) / "session.npz", allow_pickle=False)
        for i, l in enumerate(z["label"]):
            got[str(l)] = (int(z["sheet"][i]), len(got), {k: z[k][i] for k in z.files})
    order = [m["label"] for m in json.loads((OUT / "brush.json").read_text())["strokes"]]
    whole = {l[1:-2] for l in order} - {l[1:-2] for l in order if l not in got}
    have = [l for l in order if l[1:-2] in whole]
    if not have:
        raise SystemExit("no complete block of four strokes in these runs")
    np.savez(path, **{k: np.array([got[l][2][k] for l in have]) for k in got[have[0]][2]})
    print(f"{len(have)} of {len(order)} strokes in {path}" + ("" if len(have) == len(order) else f"; sheets still to draw: {sorted({m['sheet'] for m in json.loads((OUT / 'brush.json').read_text())['strokes'] if m['label'] not in have})}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--join", nargs="+", metavar="RUN", help="folders of draw.py runs, oldest first")
    ap.add_argument("--to", default=str(OUT / "session.npz"))
    a = ap.parse_args()
    join(a.join, a.to) if a.join else write()
