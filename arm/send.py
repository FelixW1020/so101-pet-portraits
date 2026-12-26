"""Draws one request of the live page: photo pose, is the iPad in its place?, the drawing, rest pose. live/server.js starts it when somebody presses Send.

    $PY send.py ../runs/speech/said/1226_000414 --i-may-move-the-arm
    $PY send.py ../runs/speech/said/1226_000414 --rest --i-may-move-the-arm      only the rest pose, after a stop

What it does stands in FOLDER/run.json {"phase": ready | drawing | resting | done | rested | stopped | failed, "why", ...}; what the arm's programs said in run.log.
SIGINT (Stop on the page) ends it at once: the pencil goes up 2 cm and the arm HOLDS there. After any trouble nothing moves until somebody asks for the rest pose.
"""
import argparse
import copy
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROGRAMS = Path(os.environ.get("ARM_PROGRAMS") or HERE)      # live/check.js: pretend ones
SPEED, MOVED = "36", 5.0                                      # mm/s; mm the iPad may lie beside its calibrated place
stopped, child, state = False, None, {}


def stop(*_):
    global stopped
    if not stopped and child and child.poll() is None:
        child.send_signal(signal.SIGINT)
    stopped = True


def tell(folder, phase, **more):
    state.update(phase=phase, at=time.time(), **more)
    (folder / "run.new").write_text(json.dumps(state)); os.replace(folder / "run.new", folder / "run.json")


def step(folder, *cmd, end=""):
    """One of the arm's programs. -> "" or why it did not get to its end. Its exit code does not tell: that is 0 after a stop too."""
    global child
    if stopped:
        return "Stopped"
    with open(folder / "run.log", "a") as log:
        log.write(f"--- {' '.join(cmd)}\n"); log.flush(); at = log.tell()
        child = subprocess.Popen([sys.executable, "-u", str(PROGRAMS / cmd[0]), *cmd[1:], "--i-may-move-the-arm"], cwd=HERE, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, text=True)
        if stopped:                                           # pressed while it started
            child.send_signal(signal.SIGINT)
        try:
            child.communicate("\n" * 80)
        except BrokenPipeError:
            child.wait()
    said = (folder / "run.log").read_text()[at:]
    if "MAY STILL BE ON THE PAPER" in said:
        state["rest"] = False                                 # nobody should send it sideways with the pencil down
        return "The pencil may still be on the glass. Look at the arm"
    m = re.search(r"^STOPPED:? ?(.*)", said, re.M)
    if m or child.returncode or end not in said:
        return (m[1] if m else (said.strip().splitlines() or ["it said nothing"])[-1])[:200]
    return ""


def out_of_place(port):
    """Why the arm should not draw where it is about to, or "". Compares the iPad with its place when the pencil touched it."""
    import cv2
    import ipad
    from page import Setup
    s, why = Setup.load(), ""
    corners, anchor = np.array([[0, 0], [1, 0], [0, 1], [1, 1.0]]), json.loads(ipad.ANCHOR.read_text())
    for _ in range(4):
        try:
            img = cv2.imdecode(np.frombuffer(urllib.request.urlopen(f"http://127.0.0.1:{port}/camera/table.jpg", timeout=8).read(), np.uint8), 1)
            t = copy.deepcopy(s); bent = ipad.place(t, ipad.see(img)[0], anchor).max()
        except Exception as e:  # noqa: BLE001  no camera, no tags: then nobody knows where the iPad is
            why = f"I can't see where the iPad is ({e})"[:200]; time.sleep(0.5); continue
        mm = float(np.linalg.norm(t.to_table(corners) - s.to_table(corners), axis=1).max() * 10)
        state["ipad_off_mm"] = round(mm, 1)
        why = "The table camera was moved, so I can't tell where the iPad is" if bent > ipad.CAMERA_MOVED else f"The iPad has moved by {mm:.0f} mm" if mm > MOVED else ""
        if not why:
            return ""
    return why


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--rest", action="store_true")
    ap.add_argument("--live", type=int, default=8770, help="port of live/server.js, which has the table camera")
    ap.add_argument("--i-may-move-the-arm", action="store_true", help="only with Felix's go-ahead (Send on the page is one), somebody at the table")
    a = ap.parse_args(); f = a.folder.resolve()
    if not a.i_may_move_the_arm:
        sys.exit("This moves the arm. It needs --i-may-move-the-arm. Nothing was sent.")
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, stop)
    lock = open(Path(os.environ.get("ARM_PROGRAMS") or HERE / "out") / "send.lock", "w")      # one arm, one program
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("The arm is already at work.")
    tell(f, "resting" if a.rest else "ready", pid=os.getpid(), rest=True, why="")
    if a.rest:
        why = step(f, "rig.py", "handoff")
        return tell(f, "stopped" if stopped else "failed" if why else "rested", why=why)
    name = re.sub(r"[^a-z]+", "_", json.loads((f / "request.json").read_text())["text"].lower()).strip("_") or "drawing"
    np.save(f / f"{name}.npy", np.load(f / "strokes.npy"))    # the iPad's page and the live page know the drawing by this name
    why = step(f, "rig.py", "photo-pose") or ("" if stopped else out_of_place(a.live))
    if not why and not stopped:
        tell(f, "drawing", began=time.time())
        why = step(f, "draw.py", "paper", str(f / f"{name}.npy"), "--ipad", "--steady", "--no-hold", "--speed", SPEED, end="Done. Holding")
    if why or stopped:
        return tell(f, "stopped" if stopped else "failed", why=why)
    tell(f, "resting", ended=time.time()); time.sleep(1.5)
    why = step(f, "rig.py", "handoff")                        # never leave it holding above the iPad: the elbow heats up
    tell(f, "stopped" if stopped else "failed" if why else "done", why=why)


if __name__ == "__main__":
    main()
