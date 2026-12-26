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
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAGE_MM, PORT = 120.0, 8766
FWD, TILT, SURFACE = 26.5, 60.0, 0.7   # cm to the page's middle, pen angle, glass above the table: 20 deg or more from every joint limit
#                                 even with a loose elbow and the iPad 1 cm off (scanned 23 Dec; 28 cm and 62.5 deg ran out of reach)
SILENT_MS = 1000                 # the page asks for news every 150 ms; quiet for longer means it is gone
PRESS = 0.15                     # cm below first touch while drawing on the glass, held there by the encoders
TAG_MM = 28.0
TAGS = {0: (-87.0, -58.0), 1: (87.0, -58.0), 2: (87.0, 0.0), 3: (87.0, 58.0), 4: (-87.0, 58.0), 5: (-87.0, 0.0)}   # mm from the middle
SCREEN_MM = (227.1, 157.8)       # 11-inch iPad, lying across the arm's front


class Screen:
    def __init__(self, url=f"http://127.0.0.1:{PORT}", size=224):
        self.url, self.size, self.touches, self.pad, self.shape, self.kept, self.at, self.sleep = url, size, [], None, None, [], 0, time.sleep
        self.next = self._get("/events?since=1000000000")["next"]

    def _get(self, path, body=None):
        r = urllib.request.Request(self.url + path, None if body is None else json.dumps(body).encode())
        with urllib.request.urlopen(r, timeout=3) as f:
            return json.loads(f.read())

    def events(self, since):
        return self._get(f"/events?since={since}")["events"]

    def alive(self, wait=5.0):
        """Raises unless exactly one page is open, in sight, past its button, and asked for news within the last second.
        A locked iPad stops asking; without this the arm would go on pressing until the iPad reports a touch.
        wait: s to give it to come back (a pause in the network). The arm stands still meanwhile."""
        t = 0.0
        while not (pads := [p for p in self._get("/pads") if p["age_ms"] < SILENT_MS]) and t < wait:
            self.sleep(0.2); t += 0.2
        if not pads:
            raise RuntimeError("the iPad went silent: is its screen on (Auto-Lock off), the page open, and both on the same network?")
        if len(pads) > 1 or self.pad not in (None, pads[0]["page"]):
            raise RuntimeError("the page is open twice, or was reloaded: leave it open on the iPad only, and start this again")
        if not pads[0]["visible"]:
            raise RuntimeError("the page is not in front on the iPad")
        if not pads[0]["ready"]:
            raise RuntimeError("the iPad's page is not ready to be drawn on: switch the eraser off, or close the sketches")
        if self.shape not in (None, [pads[0]["w"], pads[0]["h"]]):
            raise RuntimeError("the page changed its size on the iPad, so it no longer lies where it was touched: was the iPad turned, or the page zoomed? Put it back, then `rig.py touch --ipad`")
        return pads[0]

    def clear(self, name=""):
        """Empty page; returns once the iPad says it shows it. name: what the arm will draw. The sketch is saved under it,
        and the page's erase buttons are locked until close(), or until this program has been silent for 30 s."""
        self.pad = self.shape = None; p = self.alive(); self.pad, self.shape = p["page"], [p["w"], p["h"]]
        n = self._get("/state")["clear"] + 1; since = self._get("/events?since=1000000000")["next"]
        self._get("/state", dict(clear=n, name=name, arm=bool(name)))
        for _ in range(40):
            if any(e["type"] == "shows" and e["clear"] == n for e in self.events(since)):
                self.kept, self.at = [], since
                return n
            self.sleep(0.1)
        raise RuntimeError("the iPad does not answer: is the page open, the screen on, and both on the same network?")

    def news(self):
        """Fetches what came in since the last look, once: with hundreds of strokes the whole log takes too long."""
        for e in self.events(self.at):
            self.at = e["n"] + 1
            if e["type"] in ("down", "stroke"):
                self.kept.append(e)

    def strokes(self):
        """The strokes on the page now: arrays of x, y (page fractions), pressure (nan without a Pencil), width mm, ms."""
        self.news(); n = self._get("/state")["clear"]
        return [np.array(e["points"], float) for e in self.kept if e["type"] == "stroke" and e["clear"] == n]

    def page(self, path=None):
        for _ in range(20):                              # every touch must have become a stroke: none lost, none unfinished
            self.sleep(0.15); self.alive(20); s = self.strokes()          # the pen is up: there is time
            if len(s) == sum(e["type"] == "down" for e in self.kept):
                break
        else:
            raise RuntimeError(f"the iPad reported {sum(e['type'] == 'down' for e in self.kept)} touches but {len(s)} finished strokes: is something resting on the glass?")
        im = ink(s, self.size); page = (0.9 * (1 - 0.95 * im)).astype(np.float32)
        if path is not None:
            import cv2
            cv2.imwrite(str(path), np.round(page * 255).astype(np.uint8))
            Path(path).with_suffix(".strokes.json").write_text(json.dumps([np.where(np.isnan(k), None, k).tolist() for k in s]))
        return page, f"{len(s)} strokes on the iPad"

    def forget(self):
        """Touches up to now do not count: before each point, so a tap reported twice is not taken for the next one."""
        self.touched(); self.next = max([self.next] + [e["n"] + 1 for e in self.events(self.next)])

    def touched(self):
        """Has it been touched since the last forget()?"""
        self.alive(); return any(e["type"] == "down" for e in self.events(self.next))

    def feel(self, ask=None, wait=0.35):
        """For Rig.touch: answers `t` when the iPad reports a touch. `ask` is asked before every step until the first touch."""
        def answer(text):
            self.sleep(wait); self.alive()
            new = [e for e in self.events(self.next) if e["type"] == "down"]
            if new:
                self.next = new[-1]["n"] + 1; self.touches.append((new[0]["x"], new[0]["y"]))
                return "t"
            return ask(text) if ask and not self.touches else ""
        return answer

    def close(self):
        try:
            self._get("/state", dict(arm=False))
        except OSError:
            pass


# -- the iPad's place from its tags
FIVE = np.array([(0.1, 0.1), (0.9, 0.1), (0.5, 0.5), (0.1, 0.9), (0.9, 0.9)])
ANCHOR, LOOK = HERE / "out/ipad_anchor.json", HERE / "out/ipad_look.json"
ANCHOR_H, CAMERA_MOVED = 3, 1.0       # hours the pairing counts; mm the page seems bent, which only a moved camera does
CAMERA = HERE.parents[1] / "hand_video" / "camera.json"
HD_TO_640 = np.array([[0.6008, 0.0009, -63.569], [-0.0009, 0.6008, 22.384]])     # this camera's two modes, measured 21 Dec (geometry_dash)


def see(img):
    """The six tags in a picture -> (mm on the screen -> pixels) as numbers, info."""
    import photo
    _, info = photo.fit(img, layout=TAGS, size=TAG_MM, min_tags=3, spread=60)     # iPadOS lays small buttons over two of them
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
    if anchor and time.time() - anchor["time"] > ANCHOR_H * 3600:
        print(f"The last touches are over {ANCHOR_H} hours old: not used."); anchor = None
    if anchor and place(s, seen, anchor).max() > CAMERA_MOVED:
        print("The camera was moved since the last touches: they are not used."); anchor = None
    if not anchor:
        s.fwd, s.left, s.turn = old
        place_roughly(s, seen, json.loads(CAMERA.read_text())["scene"]["table_cm_to_px"])
    print(f"{info['tags']} of 6 tags, fit within {info['worst_px']:.1f} px. " + (f"Exact, if the camera has not been moved since the touches at {time.strftime('%H:%M', time.localtime(anchor['time']))}." if anchor else "Rough (a centimetre or so): the touches will place it exactly."))
    print("\n".join(advice(s)))
    LOOK.write_text(json.dumps(dict(seen=seen, time=time.time())))
    moved = np.hypot(s.fwd - old[0], s.left - old[1])
    if save:
        if s.paper_measured and (moved > 1 or abs(s.turn - old[2]) > 2):
            s.forget_paper(); print("It moved far enough to need new touches: `rig.py touch --ipad`.")
        s.save(); print("Saved in setup.json.")


def ink(strokes, size=224, over=12):
    """What the iPad shows of these strokes, (size, size), 0-1."""
    import cv2
    n = size * over; im = np.zeros((n, n), np.uint8); k = n * 16
    for s in strokes:
        q = np.round((s[:, :2] * n - 0.5) * 16).astype(int)
        for i in range(len(s)):
            cv2.line(im, tuple(map(int, q[max(i - 1, 0)])), tuple(map(int, q[i])), 255, max(1, 2 * round((s[i, 3] / PAGE_MM * n - 1.4) / 2)), cv2.LINE_AA, 4)   # OpenCV draws an even width 1.4 px too wide, an odd one 2.4
    return cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def test_place(shot, ok, ppm=8):
    """Pictures of the real page from a made-up camera, with the iPad pushed about: is its place found again?"""
    import cv2
    import photo
    from page import Setup
    W, H = photo.SHEET_MM; g = cv2.cvtColor(shot, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255; k = shot.shape[1] / 1180 * 132 / 25.4
    rng = np.random.default_rng(1); view = photo.View(look_down=37.8, dist=800, bend=0.03, turn=4, roll=1.0, aim=(5, 10))

    def picture(dx, dy, turn, view=view):                                       # mm right, mm away from the arm, deg clockwise as drawn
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
    bent = []
    for kw in (dict(look_down=39.8), dict(look_down=35.8), dict(turn=8), dict(dist=830)):           # the camera moved, not the iPad
        k2 = {**dict(look_down=37.8, dist=800, bend=0.03, turn=4, roll=1.0, aim=(5, 10)), **kw}
        bent.append(place(Setup(surface=SURFACE), see(picture(0, 0, 0, photo.View(**k2)))[0], anchor).max())
    still = max(place(Setup(surface=SURFACE), see(picture(*p))[0], anchor).max() for p in ((6, -4, 2), (10, 9, 4)))
    print(f"        page seems bent by {', '.join(f'{v:.1f}' for v in bent)} mm after moving the camera (2 deg up, 2 deg down, 4 deg round, 3 cm back), {still:.1f} mm if only the iPad moved")
    ok("before any touch: roughly", max(rough) < 8, f"within {', '.join(f'{v:.1f}' for v in rough)} mm, if the camera did not move since its old calibration")


def test_sketches(ok):
    """Eraser, Undo, Erase all, the saved sketches and the gallery, by pressing the page's own buttons."""
    import cv2
    tmp = Path(tempfile.mkdtemp()); port = PORT + 22; url = f"http://127.0.0.1:{port}"
    serve = lambda: subprocess.Popen(["node", str(HERE.parent / "ipad/server.js"), str(port), str(tmp / "s.jsonl")], stdout=subprocess.DEVNULL)

    def chrome(path, shot):
        subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={tmp / shot}", "--no-first-run",
                        "--window-size=1180,820", "--virtual-time-budget=6000", f"--screenshot={tmp / shot}.png", url + path], check=True, capture_output=True, timeout=40)
        (HERE / "out").mkdir(exist_ok=True); im = cv2.imread(str(tmp / shot) + ".png"); cv2.imwrite(str(HERE / f"out/ipad_{shot}.png"), im); return im
    server = serve()
    try:
        time.sleep(0.6); scr = Screen(url); chrome("/#selftest-tools", "tools"); got = scr._get("/sketches"); one = scr._get(f"/sketches/{got[-1]['id']}.json") if got else {}
        ok("Erase all starts a new sketch and keeps the old one", [(g["lines"], g["now"], g["by"]) for g in got] == [(2, True, "hand"), (2, False, "hand")], str([(g["lines"], g["now"]) for g in got]))
        ok("eraser and Undo work on whole lines, and the sketch remembers every step", [i["op"] for i in one.get("items", [])] == ["stroke"] * 3 + ["erase", "restore", "erase"] and one["items"][3]["ids"] == [one["items"][1]["id"]] and one["items"][5]["ids"] == [one["items"][2]["id"]], " ".join(i["op"] for i in one.get("items", [])))
        ok("the eraser never counts as a touch", sum(e["type"] == "down" for e in scr.events(0)) == 5, f"{sum(e['type'] == 'down' for e in scr.events(0))} touches for 5 lines")
        im = chrome("/", "reloaded"); k = 132 / 25.4; at = lambda x, y: int(im[round(410 + y * k), round(590 + x * k)].max())
        ok("a reloaded page shows the drawing again", at(-30, -30) < 60 and at(-30, 30) < 60 and at(-30, 0) > 150)
        server.terminate(); server.wait(); server = serve(); time.sleep(0.6)
        ok("sketches outlive a restart of the server", [g["id"] for g in scr._get("/sketches")] == [g["id"] for g in got] and scr._get("/state")["clear"] == 1)
        scr._get("/state", dict(clear=2, name="circle", arm=True)); line = lambda y: [[x / 20, y, None, 1.2, 1e12 + 100 * x] for x in range(21)]
        scr._get("/ev", dict(page="p", events=[dict(seq=0, type="stroke", clear=2, points=line(0.5))]))

        def refused(path, body):
            try:
                scr._get(path, body); return False
            except urllib.error.HTTPError as e:
                return e.code == 409
        busy = refused("/erase", {}); scr.close(); mine = scr._get("/sketches")[0]
        ok("nobody erases while the arm draws, and its sketch carries its name", busy and (mine["by"], mine["name"], mine["lines"]) == ("arm", "circle", 1) and not scr._get("/state")["busy"])
        kept = refused("/delete", dict(id=mine["id"])); scr._get("/erase", {}); scr._get("/delete", dict(id=mine["id"]))
        ok("a sketch can be deleted once it is off the page, into a folder", kept and len(scr._get("/sketches")) == 2 and len(list((tmp / "sketches/deleted").iterdir())) == 2)
        chrome("/gallery", "gallery"); chrome(f"/gallery?id={got[-1]['id']}", "sketch")
    finally:
        server.terminate()
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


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
                        "--force-device-scale-factor=2", "--window-size=1180,820", "--virtual-time-budget=6000", f"--screenshot={tmp / 'page.png'}", f"http://127.0.0.1:{port}/#selftest"], check=True, capture_output=True, timeout=40)
        sys.path.insert(0, str(HERE.parent / "ipad")); import make_page
        pads = scr._get("/pads")
        ok("the page served is the newest, and tells its size", make_page.page == (HERE.parent / "ipad/index.html").read_text() and len(pads) == 1 and pads[0]["w"] == 1180 and [pads[0]["w"], pads[0]["h"]] in [[e["w"], e["h"]] for e in scr.events(0) if e["type"] == "screen"] and pads[0]["ready"], str(pads))
        im = cv2.imread(str(tmp / "page.png")); k = im.shape[1] / 1180 * 132 / 25.4; mid = np.array([im.shape[1], im.shape[0]]) / 2
        found = photo.find_tags(im, TAGS)
        far = [np.abs((c.mean(0) - mid) / k - TAGS[i]).max() for i, c in found.items()]
        ok("six tags on the screen, where the camera code expects them", len(found) == 6 and max(far) < 0.2, f"{len(found)} found, {max(far, default=9):.2f} mm off at most")
        s = scr.strokes(); ok("all strokes arrive whole", [len(x) for x in s] == [41, 31, 4000], f"{[len(x) for x in s]} points, each once, though three posts went wrong")
        ok("in the right place", len(s) == 3 and np.abs(s[1][[0, -1], :2] - [[.25, .75], [.75, .75]]).max() < 0.005, "" if len(s) < 3 else f"the finger's line ends at {np.round(s[1][[0, -1], :2] * 120, 1).tolist()} mm")
        ok("the Pencil's pressure makes the width, a finger has none", len(s) == 3 and np.nanmax(s[0][:, 3]) > 3.5 and s[0][0, 3] < 0.8 and np.isnan(s[1][:, 2]).all() and np.ptp(s[1][:, 3]) == 0)
        half = 60 * k; shot = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[int(mid[1] - half):int(mid[1] + half), int(mid[0] - half):int(mid[0] + half)]
        shot = cv2.resize(np.clip((160 - shot.astype(np.float32)) / (160 - 17), 0, 1), (224, 224), interpolation=cv2.INTER_AREA); mine = ink(s)   # 160: the page's thin grey frame does not count
        ok("ipad.ink() draws what the screen shows", (np.abs(shot - mine)).sum() / shot.sum() < 0.08, f"differs on {100 * np.abs(shot - mine).sum() / shot.sum():.0f}% of the ink")
        test_place(im, ok); test_sketches(ok)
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
                    print(f"screen {e['w']} x {e['h']} points, of which Safari's bars {e.get('bars', 0)}", flush=True)
            time.sleep(0.3)
    else:
        raise SystemExit(__doc__)
