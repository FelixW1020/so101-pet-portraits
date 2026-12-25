"""Say an animal, see the sketch, and let the arm draw it on the iPad.

    .venv/bin/python talk.py                        # speak; sketches appear on the Mac, the arm stays still
    .venv/bin/python talk.py --arm                  # the same, and a sketch you accept is drawn by the arm
    .venv/bin/python talk.py --text "a sitting cat" # typed instead of spoken, one sketch, then ends
    .venv/bin/python talk.py --artist model         # always the trained artist instead of the drawing library

The library (library.py) is the default because it won the test: a finished drawing of the same animal in the pose asked for. An animal
that is not in it goes to the trained artist, which then only guesses.

At every question you can type or, with an empty Enter, speak. The arm moves only after the sketch was accepted AND a
typed "go": a misheard word must never start a motor. Every request is kept in ../runs/speech/said/.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import listen
from net import Words, join, load, sample  # also sets the import path for the next lines
from library import FILE, Library
from data import curve, draw  # ../artist
from pick import Picker

HERE = Path(__file__).resolve().parent
ROOT, SAID = HERE.parent, HERE.parent / "runs/speech/said"
MODEL = HERE / "artist.pt"
PRESS, SPEED = "0.6", "36"     # cm below first touch and mm/s: the settings of the third dog, 24 Dec
YES, NO, STOP = ({"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "good", "perfect", "draw it", "y"},
                 {"no", "nope", "another", "again", "another one", "next", "n", "try again"}, {"stop", "quit", "cancel", "never mind", "q", "back"})


class Shelf:
    """Drawings from the library, the ones that fit the words best first."""

    def __init__(self, artist):
        self.lib, self.artist = Library.load(), artist

    def sketches(self, text, seed, animal=None):
        found = self.lib.find(text, animal, 8)
        if not found:
            return self.artist().sketches(text, seed)
        return [(self.lib.drawing(i), int(self.lib.n[i])) for i in found]


class Artist:
    def __init__(self, path, guidance=None):
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model, encoder = load(path, self.dev)
        self.words = Words(encoder).to(self.dev)
        side = Path(path).with_suffix(".json")  # the settings that scored best on the tuning list, written after evaluate.py
        best = dict(guidance=3.0, join=6.0, tries=8) | (json.loads(side.read_text()) if side.exists() else {})
        self.guidance, self.reach, self.tries = guidance or best["guidance"], best["join"], best["tries"]
        self.picker = Picker(self.dev)

    def sketches(self, text, seed, animal=None):
        """Several sketches, the one that looks most like the request first."""
        n = max(2, self.tries)
        feats = [f.expand(n, *f.shape[1:]) for f in self.words([text])]
        c, k = sample(self.model, feats, guidance=self.guidance, gen=torch.Generator(self.dev).manual_seed(seed))
        c, k = join(c.cpu(), k.cpu(), self.reach) if self.reach else (c.cpu(), k.cpu())
        fit = self.picker.fit(list(zip(c, k)), [text] * n)
        return [(c[i, :int(k[i])].numpy(), int(k[i])) for i in fit.argsort(descending=True).tolist() if k[i] >= 3]


def picture(ctrl, text, path):
    """The sketch as the arm will draw it, with the text above."""
    page = cv2.cvtColor(draw(ctrl, 720, 0.7), cv2.COLOR_GRAY2BGR)
    top = np.full((56, 720, 3), 255, np.uint8)
    cv2.putText(top, text[:58], (16, 38), 0, 0.75, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.concatenate([top, page]))


def answer(question, mic=None):
    """Typed or spoken -> plain lower-case words."""
    s = input(question)
    if not s.strip():
        audio, spoke = listen.record(6, device=mic)
        s = listen.transcribe(audio) if spoke else ""
        print(f"   I heard: {s or '(nothing)'}")
    return re.sub(r"[^a-z ]", "", s.lower()).strip()


def move(ctrl, folder):
    """The sequence that drew the three dogs: photo pose, drawing, rest pose. Any trouble ends in the rest pose or stops."""
    env = subprocess.run(["bash", "-c", "source ~/so101/config.sh && echo $PY"], capture_output=True, text=True, check=True).stdout.strip()
    arm, ok = ROOT / "arm", "--i-may-move-the-arm"
    file = folder / (re.sub(r"[^a-z]+", "_", json.loads((folder / "request.json").read_text())["text"].lower()).strip("_") + ".npy")
    np.save(file, ctrl)                               # the iPad's sketch and the live page carry the file's name
    run = lambda *c, t=60: subprocess.run([env, "-u", *map(str, c), ok], cwd=arm, input="\n" * 40, text=True, capture_output=True, timeout=t)
    r = run("rig.py", "photo-pose")
    said = r.stdout + r.stderr
    if r.returncode or re.search(r"stopped|error|refused", said, re.I):
        print("   The arm did not reach its photo pose, so nothing is drawn:\n" + said[-600:])
        return False
    p = subprocess.Popen([env, "-u", "draw.py", "paper", str(file), "--ipad", "--press", PRESS, "--no-hold", "--speed", SPEED, ok],
                         cwd=arm, stdin=subprocess.PIPE, text=True)
    try:
        p.communicate("\n" * 40)
    except KeyboardInterrupt:  # Ctrl-C reaches draw.py too, which lifts the pen; wait for it
        p.wait(timeout=30)
    r = run("rig.py", "handoff")  # never leave it holding above the iPad: the elbow heats up
    print("   " + (r.stdout.strip().splitlines() or ["The rest pose gave no answer: look at the arm."])[-1])
    return p.returncode == 0


def one(artist, text, a, animal=None):
    """Sketches for one request until one is accepted. -> True if it was drawn or accepted."""
    folder = SAID / time.strftime("%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    if not animal or (isinstance(artist, Shelf) and not artist.lib.of.get(animal)):
        print("   I have no drawings of that animal, so this is a guess.")
    seed, queue, t = int(time.time()), [], time.time()
    for turn in range(1, 100):
        if not queue:
            queue, seed = artist.sketches(text, seed, animal), seed + 1
            if not queue:
                print("   I could not make a sketch of that.")
                return False
        ctrl, n = queue.pop(0)
        f = folder / f"sketch_{turn}.png"
        picture(ctrl, text, f)
        mm = 120 * np.linalg.norm(np.diff(curve(ctrl), axis=1), axis=-1).sum()
        print(f"   Sketch {turn}: {n} strokes, {mm / 10:.0f} cm of line ({time.time() - t:.1f} s)  {f}")
        (folder / "request.json").write_text(json.dumps(dict(text=text, animal=animal, sketch=turn, strokes=n, artist=type(artist).__name__)))
        np.save(folder / "strokes.npy", ctrl)
        if not a.no_window:
            subprocess.run(["open", str(f)])
        if a.text:
            return True
        while True:
            t, w = time.time(), answer("   Draw this one? yes / another / stop (type, or Enter and speak)  ", a.mic)
            if w in YES | NO | STOP:
                break
        if w in STOP:
            return False
        if w in YES:
            break
    if not a.arm:
        print(f"   Accepted. The arm is off in this mode (start with --arm). Strokes: {folder / 'strokes.npy'}")
        return True
    if input('   The arm will move for about 4 minutes. Clear the iPad page, hands away, then type "go": ').strip().lower() != "go":
        print("   Nothing moved.")
        return False
    return move(ctrl, folder)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--artist", choices=["library", "model"], default="library")
    ap.add_argument("--guidance", type=float)
    ap.add_argument("--text")
    ap.add_argument("--arm", action="store_true", help="let accepted sketches be drawn; somebody at the table")
    ap.add_argument("--mic", help="part of the microphone's name (default: the Mac's choice)")
    ap.add_argument("--no-window", action="store_true")
    a = ap.parse_args()
    if a.arm and not sys.stdin.isatty():
        sys.exit("--arm needs a person at the keyboard.")
    print("Loading...", flush=True)
    trained = functools.cache(lambda: Artist(a.model, a.guidance))      # loaded only when needed: it takes 8 GB
    if a.artist == "library" and not FILE.exists():
        print(f"   There is no drawing library ({FILE.name}), so the trained artist draws.")
    artist = Shelf(trained) if a.artist == "library" and FILE.exists() else trained()
    if a.text:
        one(artist, listen.understand(a.text)["want"], a, listen.understand(a.text)["animal"])
        return
    listen.transcribe(np.zeros(listen.RATE, np.float32))
    while True:
        input("\nPress Enter and say what to draw (Ctrl-C ends)  ")
        audio, spoke = listen.record(device=a.mic)
        u = listen.understand(listen.transcribe(audio) if spoke else "")
        print(f"   I heard: {u['want'] or '(nothing)'}")
        if u["want"]:
            one(artist, u["want"], a, u["animal"])


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
        os._exit(0)
