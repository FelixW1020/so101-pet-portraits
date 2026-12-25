"""trace.py on pictures whose strokes are known, on colouring-book pages drawn here, on pictures to throw away, and
on doodles. Pictures and sheets go to runs/speech/trace/. Exit code 1 when anything fails.

    python test_trace.py                                                   # under a minute
    python trace.py sheet ../runs/speech/trace/pages --n 25 --out s.png    # then look at them
"""
import sys
import time

import cv2
import numpy as np

import trace as T

OUT = T.HERE.parent / "runs/speech/trace"


# ---------------------------------------------------------------- pictures with known lines, in page units 0-1
def spline(pts, close=False, k=24):
    """A smooth line through the points (Catmull-Rom)."""
    p = np.array(pts, float)
    q = np.vstack([p[-1], p, p[:2]]) if close else np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, k, endpoint=False)[:, None]
    out = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
           for a, b, c, d in zip(q, q[1:], q[2:], q[3:])]
    return np.vstack(out + [q[-2][None]])


def ring(x, y, a, b=None, turn=0.0, lo=0.0, hi=1.0):
    u = 2 * np.pi * np.linspace(lo, hi, 60)
    q = np.stack([a * np.cos(u), (b or a) * np.sin(u)], 1)
    c, s = np.cos(turn), np.sin(turn)
    return q @ np.array([[c, s], [-s, c]]) + [x, y]


class Page:
    """Black lines on white, as an image model would draw them."""

    def __init__(self, size=1024, width=9, double=0.0):
        self.size, self.width, self.double, self.eyes = size, width, double, []
        self.g = np.full((size * 2, size * 2), 255, np.uint8)  # drawn at twice the size for soft edges

    def _px(self, p):
        return np.round(np.asarray(p) * self.size * 2).astype(np.int32)

    def line(self, p, width=None):
        w = 2 * (width or self.width)
        if self.double:                 # two edges with white between them
            cv2.polylines(self.g, [self._px(p)], False, 0, int(w + 2 * self.double * self.size), cv2.LINE_AA)
            cv2.polylines(self.g, [self._px(p)], False, 255, int(2 * self.double * self.size - w), cv2.LINE_AA)
        else:
            cv2.polylines(self.g, [self._px(p)], False, 0, int(w), cv2.LINE_AA)

    def fill(self, p, tone=0):
        cv2.fillPoly(self.g, [self._px(p)], tone, cv2.LINE_AA)

    def shape(self, p):
        """A closed shape in front of what is there."""
        self.fill(p, 255)
        self.line(np.vstack([p, p[:1]]))

    def eye(self, x, y, r=0.012, light=True):
        self.eyes.append((x, y))
        self.fill(ring(x, y, r, r * 1.15))
        if light and r > 0.01:
            self.fill(ring(x - r * 0.3, y - r * 0.4, r * 0.3), 255)

    def image(self, noise=0.0, rng=None):
        g = cv2.resize(self.g, (self.size, self.size), interpolation=cv2.INTER_AREA).astype(np.float32)
        if noise:
            r = rng or np.random.default_rng(0)
            light = cv2.resize(r.normal(0, 1, (5, 5)).astype(np.float32), g.shape, interpolation=cv2.INTER_CUBIC)
            g = g * (1 - 0.04 * noise + 0.03 * noise * light) + r.normal(0, 5 * noise, g.shape)
        return g.clip(0, 255).astype(np.uint8)


def cat(p):
    p.line(spline([(.70, .84), (.84, .80), (.90, .66), (.83, .56), (.80, .64)]))
    p.shape(spline([(.36, .46), (.30, .62), (.29, .80), (.34, .88), (.50, .89), (.68, .88), (.75, .76), (.70, .58), (.60, .46)], True))
    p.shape(np.array([(.27, .27), (.27, .10), (.40, .18)]))
    p.shape(np.array([(.57, .18), (.70, .10), (.70, .27)]))
    p.shape(ring(.485, .31, .225, .175))
    p.eye(.40, .29, .020), p.eye(.57, .29, .020)
    p.fill(np.array([(.465, .355), (.505, .355), (.485, .378)]))
    p.line(spline([(.485, .378), (.475, .405), (.44, .41)])), p.line(spline([(.485, .378), (.495, .405), (.53, .41)]))
    for s in (-1, 1):
        for d in (-.02, .01, .04):
            p.line([(.485 + s * .13, .37 + d * .5), (.485 + s * .30, .36 + 1.6 * d)], p.width * .6)
    p.line(spline([(.42, .60), (.41, .74), (.42, .87)])), p.line(spline([(.56, .60), (.57, .74), (.56, .87)]))
    for x in (.37, .395, .585, .61):
        p.line([(x, .85), (x, .885)], p.width * .7)


def fish(p):
    p.shape(np.array([(.74, .50), (.93, .32), (.88, .50), (.93, .68)]))
    p.shape(spline([(.42, .32), (.52, .18), (.66, .26), (.62, .38)], True))
    p.shape(spline([(.08, .52), (.22, .34), (.46, .28), (.66, .38), (.78, .50), (.66, .62), (.46, .72), (.22, .68)], True))
    p.line(ring(.24, .50, .16, .19, 0, -.16, .16))
    p.line(ring(.22, .45, .033)), p.eye(.22, .45, .016, False)
    p.line(spline([(.09, .55), (.13, .57), (.17, .55)]))
    for x in (.50, .58, .66):
        for y in (.42, .50, .58):
            p.line(ring(x, y, .03, .035, 0, -.25, .25), p.width * .7)
    p.shape(spline([(.42, .52), (.54, .55), (.52, .62), (.42, .58)], True))


def owl(p):
    p.line(spline([(.14, .82), (.4, .84), (.86, .81)]))
    p.shape(spline([(.30, .16), (.50, .20), (.70, .16), (.72, .34), (.76, .56), (.66, .78), (.50, .83), (.34, .78), (.24, .56), (.28, .34)], True))
    p.line(spline([(.28, .42), (.20, .60), (.32, .76)])), p.line(spline([(.72, .42), (.80, .60), (.68, .76)]))
    for s in (-1, 1):
        p.shape(ring(.5 + s * .095, .32, .085))
        p.eye(.5 + s * .085, .32, .042)
    p.shape(np.array([(.47, .37), (.53, .37), (.50, .43)]))
    for y, k in ((.52, 3), (.60, 4), (.68, 3)):
        for i in range(k):
            p.line(ring(.5 + (i - (k - 1) / 2) * .075, y, .035, .03, 0, 0, .5), p.width * .7)
    for x in (.42, .45, .48, .55, .58, .61):
        p.line([(x, .81), (x, .86)])


def elephant(p):
    p.line(spline([(.84, .42), (.90, .50), (.89, .62)]))
    p.shape(np.vstack([spline([(.30, .34), (.50, .27), (.72, .29), (.85, .42), (.84, .60), (.84, .84)]), [(.72, .84)],
                       spline([(.72, .84), (.71, .68), (.60, .66), (.50, .68)]), [(.49, .84), (.37, .84)], spline([(.37, .84), (.35, .62), (.28, .5)])]))
    p.shape(spline([(.33, .30), (.22, .24), (.12, .34), (.13, .50), (.12, .64), (.08, .74), (.13, .77), (.18, .68), (.21, .56), (.31, .52), (.38, .42)], True))
    p.shape(spline([(.32, .27), (.44, .24), (.50, .36), (.45, .52), (.36, .54), (.32, .42)], True))
    p.eye(.215, .38, .011, False)
    p.line(spline([(.19, .55), (.16, .58), (.14, .55)]))
    for x in (.38, .41, .44, .73, .76, .79):
        p.line(ring(x + .012, .84, .014, .02, 0, .5, 1), p.width * .7)
    for y in (.56, .61, .66):
        p.line(spline([(.125, y + .02), (.15, y + .028), (.18, y + .015)]), p.width * .6)


def snail(p):
    p.line(spline([(.12, .74), (.20, .78), (.60, .80), (.90, .78)]))
    p.line(spline([(.90, .78), (.78, .70), (.70, .66)])), p.line(spline([(.12, .74), (.13, .58), (.10, .46), (.17, .40), (.26, .46), (.30, .62), (.36, .70)]))
    p.line(spline([(.13, .42), (.10, .30)])), p.line(spline([(.20, .41), (.22, .28)]))
    p.eye(.10, .29, .013, False), p.eye(.22, .27, .013, False)
    p.line(spline([(.125, .55), (.15, .57), (.18, .55)]))
    u = np.linspace(0, 1, 200)
    a, r = 2.6 * 2 * np.pi * u + .9, .235 * (1 - u) ** .8 + .012
    p.line(np.stack([.55 + r * np.cos(a), .50 + r * np.sin(a)], 1))


ANIMALS = dict(cat=cat, fish=fish, owl=owl, elephant=elephant, snail=snail)
KINDS = dict(thin=(1024, 4, 0, 0), thick=(1024, 14, 0, 0), double=(1024, 4, .010, 0), noisy=(1024, 8, 0, 1.5), small=(400, 3, 0, .5))


def pages():
    rng = np.random.default_rng(0)
    for name, f in ANIMALS.items():
        for kind, (size, width, double, noise) in KINDS.items():
            p = Page(size, width, double)
            f(p)
            yield name, kind, p, p.image(noise, rng)


# ---------------------------------------------------------------- checks
failed = []


def check(ok, what):
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        failed.append(what)


def limits(s, n):
    """What FORMAT.md promises about every drawing -> what is wrong with this one."""
    c, bad = s[:n], []
    p = T.D.curve(c) * 120
    box = np.ptp(p, axis=1)
    if s.shape != (32, 4, 2) or s.dtype != np.float32 or not np.isfinite(s).all() or not 1 <= n <= 32 or s[n:].any():
        bad.append("shape")
    if T.D.length(c).min() * 120 < 8:
        bad.append(f"stroke of {T.D.length(c).min() * 120:.2f} mm")
    if box.max(1).min() < 5:
        bad.append(f"detail of {box.max(1).min():.2f} mm")
    if p.min() < 4.8 or p.max() > 115.2:
        bad.append("ink in the margin")
    if not 0.85 <= np.ptp(p.reshape(-1, 2), axis=0).max() / 120 <= 0.92:
        bad.append(f"fills {np.ptp(p.reshape(-1, 2), axis=0).max() / 120:.3f}")
    if (c[:, 0].sum(1) > c[:, 3].sum(1) + 1e-6).any():
        bad.append("direction")
    return bad


def apart(a, b):
    """Distance in mm from each point of a to the nearest point of b, both in page fractions."""
    return np.linalg.norm(a[:, None] - b[None], axis=-1).min(1) * 120


def dense(c):
    u = np.linspace(0, 1, 200)
    B = np.stack([(1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u ** 2 * (1 - u), u ** 3])
    return np.einsum("nkd,kt->ntd", c, B).reshape(-1, 2)


def known_strokes(rng, count, gap=0.06):
    """Random cubics of 12-60 mm that stay clear of each other, so that each should come back as one stroke. They
    lie inside a circle of four strokes, because loose lines count as several objects."""
    k = .5523 * .42
    out = [np.array(c) + .5 for c in ([(-.42, 0), (-.42, -k), (-k, -.42), (0, -.42)], [(0, -.42), (k, -.42), (.42, -k), (.42, 0)],
                                      [(.42, 0), (.42, k), (k, .42), (0, .42)], [(0, .42), (-k, .42), (-.42, k), (-.42, 0)])]
    while len(out) < count + 4:
        L, a, k = rng.uniform(.10, .50), rng.uniform(0, 6.3), rng.uniform(-1.2, 1.2, 2)
        u = np.array([a, a + k[0], a + k[0] + k[1]])
        c = np.vstack([[0, 0], np.cumsum(np.stack([np.cos(u), np.sin(u)], 1) * L / 3, 0)]) + rng.uniform(.1, .9, 2)
        p = dense(c[None])
        if np.linalg.norm(p - .5, axis=1).max() < .42 and all(np.linalg.norm(p[:, None] - dense(o[None])[None], axis=-1).min() > gap for o in out):
            out.append(c)
    return np.stack(out)


def test_known():
    print("known strokes, drawn and traced")
    rng = np.random.default_rng(3)
    for size, width in ((1024, 3), (1024, 8), (1024, 16), (512, 4), (2048, 14)):
        there, back, extra, bad = [], [], [], []
        for _ in range(8):
            c = known_strokes(rng, 9)
            p = Page(size, width)
            for x in c:
                p.line(dense(x[None]))
            s, n, info = T.trace(p.image())
            truth, got = dense(c) * size * info["scale"] + info["shift"], dense(s[:n])
            there.append(apart(truth, got)), back.append(apart(got, truth)), extra.append(n)
            bad += limits(s, n)
        there, back = np.concatenate(there), np.concatenate(back)
        check(max(there.mean(), back.mean()) < .35 and max(np.percentile(there, 99), np.percentile(back, 99)) < 1.2 and abs(np.mean(extra) - 13) <= 1.5 and not bad,
              f"{size} px, line {width} px: error mean {there.mean():.2f}, 99% {np.percentile(there, 99):.2f} mm; back {back.mean():.2f}, {np.percentile(back, 99):.2f} mm; "
              f"{np.mean(extra):.1f} strokes for 13 {bad or ''}")
    p = Page(1024, 10)
    p.line([(.1, .1), (.9, .9)]), p.line([(.1, .9), (.9, .1)]), p.line([(.1, .5), (.9, .5)])
    s, n, _ = T.trace(p.image())
    check(n == 3, f"three lines crossing in one point: {n} strokes")


def eyes_found(p, s, n, info):
    """Is there a closed line around every eye, about as large as it should be?"""
    page = np.zeros((960, 960), np.uint8)
    cv2.polylines(page, [np.round(c * 960).astype(np.int32) for c in T.D.curve(s[:n])], False, 1, 1)
    _, lab, st, _ = cv2.connectedComponentsWithStats(1 - page, connectivity=4)
    good = 0
    for e in p.eyes:
        x, y = np.round((np.array(e) * p.size * info["scale"] + info["shift"]) * 960).astype(int)
        w, h = st[lab[y, x], 2:4] / 8
        good += lab[y, x] > 0 and 3.5 < min(w, h) and max(w, h) < 17
    return good


def test_pages():
    print("colouring-book pages")
    total, took, folder = {}, [], OUT / "pages"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "items.jsonl", "w") as f:
        for name, kind, p, img in pages():
            cv2.imwrite(str(folder / f"{name}_{kind}.png"), img)
            f.write(f'{{"file": "{name}_{kind}.png", "animal": "{name}", "text": "a {name}", "id": "{name}_{kind}"}}\n')
            t = time.time()
            s, n, info = T.trace(img)
            took.append(time.time() - t)
            total[name, kind] = info["length_mm"]
            found = eyes_found(p, s, n, info)
            bad = limits(s, n)
            check(info["covered"] > .9 and info["stray"] < .02 and found == len(p.eyes) and not bad,
                  f"{name} {kind}: {n} strokes, covered {info['covered']:.2f}, stray {info['stray']:.2f}, eyes {found} of {len(p.eyes)} {bad or ''}")
        cv2.imwrite(str(folder / "blank.png"), np.full((512, 512), 255, np.uint8))
        f.write('{"file": "blank.png", "animal": "cat", "text": "a cat", "id": "blank"}\n')
    ratio = [total[a, "double"] / total[a, "thin"] for a in ANIMALS]
    check(max(ratio) < 1.1 and min(ratio) > .7, "length of double outlines against single lines: " + ", ".join(f"{r:.2f}" for r in ratio))
    check(np.mean(took) < .3, f"{np.mean(took):.2f} s a picture, slowest {max(took):.2f} s, one core")


def test_reject():
    print("pictures to throw away")
    rng = np.random.default_rng(1)

    def page(*what, width=8):
        p = Page(1024, width)
        for w in what:
            w(p)
        return p.image()
    half = lambda f, dx, dy=0.25, k=0.45: cv2.warpAffine(page(f), np.float32([[k, 0, dx * 1024], [0, k, dy * 1024]]), (1024, 1024), flags=cv2.INTER_AREA, borderValue=255)
    grid, fur, shade = Page(1024, 4), Page(1024, 5), page(elephant).astype(float)
    for a in np.linspace(.1, .9, 22):
        grid.line([(a, .1), (a, .9)]), grid.line([(.1, a), (.9, a)])
    for x, y in rng.uniform(.12, .88, (260, 2)):
        a = rng.uniform(0, 6.3)
        fur.line([(x, y), (x + .05 * np.cos(a), y + .05 * np.sin(a))])
    solid = cv2.morphologyEx(255 - page(elephant), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cv2.floodFill(solid, None, (600, 500), 255), cv2.floodFill(solid, None, (400, 400), 255)
    inside = np.zeros((1026, 1026), np.uint8)
    cv2.floodFill((page(elephant) > 128).astype(np.uint8), inside, (0, 0), 1, flags=4 | cv2.FLOODFILL_MASK_ONLY)
    shade[inside[1:-1, 1:-1] == 0] *= .7
    for want, img in {"blank": np.full((1024, 1024), 250, np.uint8), "blank ": (250 + rng.normal(0, 3, (1024, 1024))).clip(0, 255).astype(np.uint8),
                      "mostly filled": 255 - solid, "mostly filled ": np.full((1024, 1024), 5, np.uint8), "shaded": shade.astype(np.uint8),
                      "more than one object": np.minimum(half(cat, 0.02), half(owl, 0.52)), "more than one object ": np.minimum(half(fish, 0.02, .1), half(fish, 0.45, .5)),
                      "runs off the picture": page(cat)[:700, 150:850], "frame": page(cat, lambda p: p.line([(.02, .02), (.98, .02), (.98, .98), (.02, .98), (.02, .02)])),
                      "too many lines": grid.image(), "too many lines ": fur.image()}.items():
        try:
            _, n, info = T.trace(img)
            got = f"kept with {n} strokes, price {info['price']}"
        except ValueError as e:
            got = str(e)
        check(got == want.strip(), f"{want.strip()}: {got}")
    for bad in ([], [[(3, 3)]]):
        try:
            T.from_polylines(bad)
            check(False, "an empty doodle was kept")
        except ValueError:
            pass


def test_doodles(each=40):
    print("Quick, Draw! doodles, from their lines and from a picture of them")
    cache = OUT / "doodles.npz"
    if not cache.exists():
        try:
            some = {}
            for a in ("dog", "owl", "fish", "sea turtle"):
                it = T.doodles(a, 150_000)
                for i in range(each):
                    for j, line in enumerate(next(it)[1]):
                        some[f"{a}/{i}/{j}"] = line.astype(np.uint8)
            np.savez_compressed(cache, **some)
        except OSError as e:
            return print("  not tested, no network:", e)
    drawings = {}
    with np.load(cache) as d:
        for k in d.files:
            drawings.setdefault(k.rsplit("/", 1)[0], []).append(d[k].astype(float))
    for way in ("lines", "picture"):
        rows, bad, no, took = [], [], [], 0
        for i, lines in enumerate(drawings.values()):
            every = np.vstack(lines)
            p = Page(512, (3, 5, 8)[i % 3])
            for x in lines:
                p.line((x - (every.min(0) + every.max(0)) / 2) / np.ptp(every, axis=0).max() * .8 + .5)
            img, t = p.image(), time.time()
            try:
                s, n, info = T.from_polylines(lines) if way == "lines" else T.trace(img)
                rows.append((info["covered"], info["stray"], n))
                bad += limits(s, n)
            except ValueError as e:
                no.append(str(e))
            took += time.time() - t
        m = np.mean(rows, 0)
        check(m[0] > .97 and m[1] < .03 and len(no) < .1 * len(drawings) and not bad,
              f"{way}: covered {m[0]:.3f}, stray {m[1]:.3f}, {m[2]:.1f} strokes, {len(no)} of {len(drawings)} rejected {sorted(set(no))}, {took / len(drawings):.3f} s each {bad[:3] or ''}")


def test_set():
    print("a folder of pictures becomes a set")
    T.prepare_pictures(OUT / "pages", OUT / "set", 2)
    c, n = np.load(OUT / "set/strokes.npy"), np.load(OUT / "set/n.npy")
    items = [T.json.loads(x) for x in open(OUT / "set/items.jsonl")]
    log = T.json.loads((OUT / "set/trace.json").read_text())
    check(c.shape == (25, 32, 4, 2) and n.shape == (25,) and n.dtype == np.uint8 and len(items) == 25 and set(items[0]) == {"animal", "text", "source", "id"}
          and log["reasons"] == {"blank": 1}, f"{len(items)} drawings, rejected: {log['reasons']}")


if __name__ == "__main__":
    T.one_thread()
    t0 = time.time()
    test_known(), test_pages(), test_reject(), test_doodles(), test_set()
    print(f"{len(failed)} failed, {time.time() - t0:.0f} s")
    sys.exit(1 if failed else 0)
