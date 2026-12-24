"""The iPad instead of paper and camera: it shows the page, says where it was touched, and is cleared by a word.

    node ../ipad/server.js                    # then open the page on the iPad (server.js says how)
    $PY ipad.py look --i-may-use-the-camera   # where does it lie? From its six tags; --save puts that in setup.json
    $PY ipad.py watch                         # print strokes as they come in (draw with a finger to try it)
    $PY ipad.py test                          # the page in a headless Chrome: tags, sizes, strokes. No iPad needed

Finding the iPad: `look` places it from its tags and the hand-video project's old camera calibration, good to a
centimetre or so. `rig.py touch --ipad` then taps five points, which places it exactly, and remembers how the tags looked
at that moment. From then on the camera is calibrated to the arm: if the iPad gets pushed, `look --save` finds it again.

Screen.page() gives what photo.Camera.page() gives (224 x 224, bare paper 0.9), so rig.py does not care which it has.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAGE_MM, PORT = 120.0, 8766
FWD, TILT, SURFACE = 26.5, 60.0, 0.7   # cm to the page's middle, pen angle, glass above the table: 20 deg or more from every joint limit
#                                 even with a loose elbow and the iPad 1 cm off (scanned 23 Dec; 28 cm and 62.5 deg ran out of reach)
PRESS = 0.3                      # cm below first touch while drawing on the glass
TAG_MM = 28.0
TAGS = {0: (-87.0, -58.0), 1: (87.0, -58.0), 2: (87.0, 0.0), 3: (87.0, 58.0), 4: (-87.0, 58.0), 5: (-87.0, 0.0)}   # mm from the middle
SCREEN_MM = (227.1, 157.8)       # 11-inch iPad, lying across the arm's front


class Screen:
    def __init__(self, url=f"http://127.0.0.1:{PORT}", size=224):
        self.url, self.size, self.touches = url, size, []
        self.next = self._get("/events?since=1000000000")["next"]

    def _get(self, path, body=None):
        r = urllib.request.Request(self.url + path, None if body is None else json.dumps(body).encode())
        with urllib.request.urlopen(r, timeout=3) as f:
            return json.loads(f.read())

    def events(self, since):
        return self._get(f"/events?since={since}")["events"]

    def clear(self):
        """Empty page; returns once the iPad says it shows it."""
        n = self._get("/state")["clear"] + 1; since = self._get("/events?since=1000000000")["next"]
        self._get("/state", dict(clear=n))
        for _ in range(40):
            if any(e["type"] == "shows" and e["clear"] == n for e in self.events(since)):
                return n
            time.sleep(0.1)
        raise RuntimeError("the iPad does not answer: is the page open, the screen on, and both on the same network?")

    def strokes(self):
        """The strokes on the page now: arrays of x, y (page fractions), pressure (nan without a Pencil), width mm, ms."""
        n = self._get("/state")["clear"]
        return [np.array(e["points"], float) for e in self.events(0) if e["type"] == "stroke" and e["clear"] == n]

    def page(self, path=None):
        time.sleep(0.15)
        s = self.strokes(); im = ink(s, self.size); page = (0.9 * (1 - 0.95 * im)).astype(np.float32)
        if path is not None:
            import cv2
            cv2.imwrite(str(path), np.round(page * 255).astype(np.uint8))
            Path(path).with_suffix(".strokes.json").write_text(json.dumps([np.where(np.isnan(k), None, k).tolist() for k in s]))
        return page, f"{len(s)} strokes on the iPad"

    def feel(self, ask=None, wait=0.35):
        """For Rig.touch: answers `t` when the iPad reports a touch. `ask` is asked before every step until the first touch."""
        def answer(text):
            time.sleep(wait)
            new = [e for e in self.events(self.next) if e["type"] == "down"]
            if new:
                self.next = new[-1]["n"] + 1; self.touches.append((new[0]["x"], new[0]["y"]))
                return "t"
            return ask(text) if ask and not self.touches else ""
        return answer

    def close(self):
        pass


# -- the iPad's place from its tags
FIVE = np.array([(0.1, 0.1), (0.9, 0.1), (0.5, 0.5), (0.1, 0.9), (0.9, 0.9)])
ANCHOR, LOOK = HERE / "out/ipad_anchor.json", HERE / "out/ipad_look.json"
CAMERA = HERE.parents[1] / "hand_video" / "camera.json"
HD_TO_640 = np.array([[0.6008, 0.0009, -63.569], [-0.0009, 0.6008, 22.384]])     # this camera's two modes, measured 21 Dec (geometry_dash)


def see(img):
    """The six tags in a picture -> (mm on the screen -> pixels) as numbers, info."""
    import photo
    _, info = photo.fit(img, layout=TAGS, size=TAG_MM)
    return dict(par=info["par"], centre=info["centre"]), info


def pixels(seen, xy):
    import photo
    return photo._project(np.array(seen["par"]), (np.asarray(xy, float) - 0.5) * PAGE_MM, np.array(seen["centre"]))


def unpixels(seen, px):
    """Which page point is at these pixels."""
    from scipy.optimize import least_squares
    px = np.asarray(px, float)
    r = least_squares(lambda v: (pixels(seen, v.reshape(-1, 2)) - px).ravel(), np.full(px.size, 0.5), x_scale=0.1)
    return r.x.reshape(-1, 2)


def place(s, seen, anchor):
    """Sets s.fwd, s.left and s.turn from how the tags look now and looked when the pen touched the screen."""
    from page import Setup
    then = Setup(fwd=anchor["fwd"], left=anchor["left"], turn=anchor["turn"])
    return s.found_at(FIVE, then.to_table(unpixels(anchor["seen"], pixels(seen, FIVE))))


def place_roughly(s, seen, table_cm_to_px, focal=640.0):
    """The same from the old calibration of the TABLE; the glass lies s.surface above it, which the camera sees shifted."""
    H = np.array(table_cm_to_px); K = np.array([[focal, 0, 320], [0, focal, 240], [0, 0, 1.0]])
    M = np.linalg.inv(K) @ H; M /= (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1])) / 2
    R = np.c_[M[:, :2], np.cross(M[:, 0], M[:, 1])]; cam = -np.linalg.inv(R) @ M[:, 2]      # the camera, cm over the table
    px = pixels(seen, FIVE) @ HD_TO_640[:, :2].T + HD_TO_640[:, 2]
    q = np.c_[px, np.ones(5)] @ np.linalg.inv(H).T; q = q[:, :2] / q[:, 2:]
    return s.found_at(FIVE, q + (cam[:2] - q) * s.surface / abs(cam[2]))


def advice(s):
    """What to do about the iPad where it lies."""
    d, l, t = s.fwd - FWD, s.left, s.turn
    say = f"The page's middle is {s.fwd:.1f} cm in front of the arm's axis, {abs(l):.1f} cm to its {'left' if l > 0 else 'right'}, turned {t:+.1f} deg."
    todo = []
    if abs(d) > 1:
        todo.append(f"{abs(d):.1f} cm {'towards' if d > 0 else 'away from'} the arm")
    if abs(l) > 1:
        todo.append(f"{abs(l):.1f} cm to the arm's {'right' if l > 0 else 'left'}")
    if abs(t) > 4:
        todo.append(f"turn it {abs(t):.0f} deg {'clockwise' if t > 0 else 'anticlockwise'} seen from above" if abs(t) < 120 else "turn it round: its marked edge belongs nearest the arm")
    return say, ("Move it " + ", ".join(todo) + ", then look again.") if todo else "It lies well."


def remember(s):
    """After the five touches: pair them with the last look, if the iPad still lay where that look saw it."""
    if not LOOK.exists():
        return "No picture of the tags yet, so a pushed iPad needs new touches (`ipad.py look` before `touch` avoids that)."
    look = json.loads(LOOK.read_text())
    if time.time() - look["time"] > 3600:
        return "The last picture of the tags is over an hour old: not paired with these touches."
    ANCHOR.write_text(json.dumps(dict(seen=look["seen"], fwd=s.fwd, left=s.left, turn=s.turn, time=time.time())))
    return "Camera and arm are paired: if the iPad gets pushed, `ipad.py look --save` finds it again."


def look(save):
    import photo
    from page import Setup
    s = Setup.load(); s.surface = s.surface or SURFACE
    Screen().clear()                                                 # is the page there?
    cam = photo.Camera()
    try:
        frames = [f for f in (cam.cap.read()[1] for _ in range(14)) if f is not None][-8:]
    finally:
        cam.close()
    import cv2
    img = np.round(np.mean(np.array(frames, np.float32), 0)).astype(np.uint8); (HERE / "out").mkdir(exist_ok=True)
    cv2.imwrite(str(HERE / "out/ipad_look.jpg"), img)
    seen, info = see(img); old = (s.fwd, s.left, s.turn); anchor = json.loads(ANCHOR.read_text()) if ANCHOR.exists() else None
    if anchor:
        place(s, seen, anchor)
    else:
        place_roughly(s, seen, json.loads(CAMERA.read_text())["scene"]["table_cm_to_px"])
    print(f"{info['tags']} of 6 tags, fit within {info['worst_px']:.1f} px. " + ("Exact, from the last touches." if anchor else "Rough (a centimetre or so): the touches will place it exactly."))
    print("\n".join(advice(s)))
    LOOK.write_text(json.dumps(dict(seen=seen, time=time.time())))
    moved = np.hypot(s.fwd - old[0], s.left - old[1])
    if save:
        if s.paper_measured and (moved > 1 or abs(s.turn - old[2]) > 2):
            s.forget_paper(); print("It moved far enough to need new touches: `rig.py touch --ipad`.")
        s.save(); print("Saved in setup.json.")


def ink(strokes, size=224, over=6):
    """What the iPad shows of these strokes, (size, size), 0-1."""
    import cv2
    n = size * over; im = np.zeros((n, n), np.uint8); k = n * 16
    for s in strokes:
        q = np.round((s[:, :2] * n - 0.5) * 16).astype(int)
        for i in range(len(s)):
            cv2.line(im, tuple(map(int, q[max(i - 1, 0)])), tuple(map(int, q[i])), 255, max(1, int(round(s[i, 3] / PAGE_MM * n))), cv2.LINE_AA, 4)
    return cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def test_place(shot, ok, ppm=8):
    """Pictures of the real page from a made-up camera, with the iPad pushed about: is its place found again?"""
    import cv2
    import photo
    from page import Setup
    W, H = photo.SHEET_MM; g = cv2.cvtColor(shot, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255; k = shot.shape[1] / 1180 * 132 / 25.4
    rng = np.random.default_rng(1); view = photo.View(look_down=37.8, dist=800, bend=0.03, turn=4, roll=1.0, aim=(5, 10))

    def picture(dx, dy, turn):                                       # mm right, mm away from the arm, deg clockwise as drawn
        c, s = np.cos(np.deg2rad(turn)), np.sin(np.deg2rad(turn)); a = ppm / k
        M = np.array([[a * c, -a * s, 0], [a * s, a * c, 0]]); m = np.array([shot.shape[1], shot.shape[0]]) / 2
        M[:, 2] = np.array([(W / 2 + dx) * ppm, (H / 2 + dy) * ppm]) - M[:, :2] @ m
        return photo.shoot(cv2.warpAffine(g, M, (round(W * ppm), round(H * ppm)), flags=cv2.INTER_AREA, borderValue=0.35), view, rng, over=2)
    # where the five points really lie, cm: screen y runs away from the arm (forward), screen x to the arm's left
    def truth(dx, dy, turn):
        c, s = np.cos(np.deg2rad(turn)), np.sin(np.deg2rad(turn)); p = (FIVE - 0.5) * PAGE_MM
        q = p @ np.array([[c, -s], [s, c]]).T + [dx, dy]; return np.c_[FWD + q[:, 1] / 10, q[:, 0] / 10]
    a = Setup(surface=SURFACE); a.found_at(FIVE, truth(0, 0, 0)); seen, _ = see(picture(0, 0, 0)); anchor = dict(seen=seen, fwd=a.fwd, left=a.left, turn=a.turn)
    grid = np.array([(x, y) for x in (-9, 0, 9) for y in (18, 25, 32)], float)       # the table, 7 mm under the glass, as the old calibration saw it
    px = view.project(np.c_[(grid[:, 0]) * 10, (grid[:, 1] - FWD) * 10, np.full(9, -10 * SURFACE)]) @ HD_TO_640[:, :2].T + HD_TO_640[:, 2]
    T = cv2.findHomography(grid[:, ::-1], px)[0]; exact, rough = [], []
    for push in ((0, 0, 0), (6, -4, 2), (-8, 7, -3), (10, 9, 4)):
        want = truth(*push); seen, info = see(picture(*push)); s = Setup(surface=SURFACE)
        place(s, seen, anchor); exact.append(np.linalg.norm(s.to_table(FIVE) - want, axis=1).max() * 10)
        place_roughly(s, seen, T); rough.append(np.linalg.norm(s.to_table(FIVE) - want, axis=1).max() * 10)
    ok("a pushed iPad is found again from its tags", max(exact) < 0.7, f"within {', '.join(f'{v:.2f}' for v in exact)} mm (worst of five points)")
    ok("before any touch: roughly", max(rough) < 8, f"within {', '.join(f'{v:.1f}' for v in rough)} mm, if the camera did not move since its old calibration")


def test():
    """The real page and server, in a headless Chrome of the iPad's size."""
    import cv2
    import photo
    ok = lambda name, good, more="": print(f"  {'pass' if good else 'FAIL'}  {name}  {more}")
    tmp = Path(tempfile.mkdtemp()); port = PORT + 21
    server = subprocess.Popen(["node", str(HERE.parent / "ipad/server.js"), str(port), str(tmp / "s.jsonl")], stdout=subprocess.DEVNULL)
    try:
        time.sleep(0.6); scr = Screen(f"http://127.0.0.1:{port}")
        subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={tmp / 'chrome'}", "--no-first-run",
                        "--force-device-scale-factor=2", "--window-size=1180,820", "--timeout=2500", f"--screenshot={tmp / 'page.png'}", f"http://127.0.0.1:{port}/#selftest"], check=True, capture_output=True, timeout=40)
        im = cv2.imread(str(tmp / "page.png")); k = im.shape[1] / 1180 * 132 / 25.4; mid = np.array([im.shape[1], im.shape[0]]) / 2
        found = photo.find_tags(im, TAGS)
        far = [np.abs((c.mean(0) - mid) / k - TAGS[i]).max() for i, c in found.items()]
        ok("six tags on the screen, where the camera code expects them", len(found) == 6 and max(far) < 0.2, f"{len(found)} found, {max(far, default=9):.2f} mm off at most")
        s = scr.strokes(); ok("both strokes arrive whole", [len(x) for x in s] == [41, 31], str([len(x) for x in s]))
        ok("in the right place", len(s) == 2 and np.abs(s[1][[0, -1], :2] - [[.25, .75], [.75, .75]]).max() < 0.005, "" if len(s) < 2 else f"the finger's line ends at {np.round(s[1][[0, -1], :2] * 120, 1).tolist()} mm")
        ok("the Pencil's pressure makes the width, a finger has none", len(s) == 2 and np.nanmax(s[0][:, 3]) > 3.5 and s[0][0, 3] < 0.8 and np.isnan(s[1][:, 2]).all() and np.ptp(s[1][:, 3]) == 0)
        half = 60 * k; shot = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[int(mid[1] - half):int(mid[1] + half), int(mid[0] - half):int(mid[0] + half)]
        shot = cv2.resize((shot < 90).astype(np.float32), (224, 224), interpolation=cv2.INTER_AREA); mine = ink(s)
        ok("ipad.ink() draws what the screen shows", (np.abs(shot - mine)).sum() / shot.sum() < 0.12, f"differs on {100 * np.abs(shot - mine).sum() / shot.sum():.0f}% of the ink")
        test_place(im, ok)
        cv2.imwrite(str(HERE / "out/ipad_page.png"), cv2.resize(im, (1180, 820), interpolation=cv2.INTER_AREA))
    finally:
        server.terminate()
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        test()
    elif sys.argv[1:2] == ["look"]:
        if "--i-may-use-the-camera" not in sys.argv:
            raise SystemExit("Not opening the camera without --i-may-use-the-camera.")
        look("--save" in sys.argv)
    elif sys.argv[1:] == ["watch"]:
        scr, seen = Screen(), 0
        while True:
            for e in scr.events(seen):
                seen = e["n"] + 1
                if e["type"] == "stroke":
                    p = np.array(e["points"], float); mm = p[:, :2] * PAGE_MM
                    print(f"{e['kind']}: {len(p)} points, {np.linalg.norm(np.diff(mm, axis=0), axis=1).sum():.0f} mm long, from {mm[0].round(1)} to {mm[-1].round(1)} mm, width {p[:, 3].min():.1f}-{p[:, 3].max():.1f} mm", flush=True)
                elif e["type"] == "screen":
                    print(f"screen {e['w']} x {e['h']} points, full screen: {e['full']}", flush=True)
            time.sleep(0.3)
    else:
        raise SystemExit(__doc__)
