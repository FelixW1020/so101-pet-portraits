"""The ears of the live page (live/server.js starts this at the first click and talks to it; not meant to be run by hand).

Reads one word per line:  warm     load Whisper, so that the next "listen" starts at once
                          listen   open the Mac's microphone, one sentence, find a drawing, save it like talk.py does
                          stop     end the sentence now
                          another  the next best drawing for the newest request
Answers with JSON lines: {"phase": ready | listening | thinking | done | nothing | unknown | silent | error, ...}

The microphone is open only in the phase "listening". Sound is never saved and never leaves the Mac. The arm is not touched here.
After ten minutes without a word it ends and frees its memory. Another microphone: MIC="part of its name" node live/server.js
"""
import json
import os
import queue
import sys
import threading
import time
import traceback

import numpy as np

import listen
from library import Library

SAID = listen.Path(__file__).resolve().parent.parent / "runs/speech/said"
IDLE = 600


def tell(phase, **more):
    print(json.dumps(dict(phase=phase, **more)), flush=True)


def save(lib, text, animal, k, folder):
    """The k-th best drawing for these words. request.json first: the page looks for strokes.npy."""
    found = lib.find(text, animal, 12)
    i = found[k % len(found)]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "request.json").write_text(json.dumps(dict(text=text, animal=animal, sketch=k + 1, strokes=int(lib.n[i]), artist="Shelf")))
    np.save(folder / "new.npy", lib.drawing(i))
    os.replace(folder / "new.npy", folder / "strokes.npy")
    tell("done", heard=text)


def hear(lib, halt):
    peak = [0.0]

    def level(v):
        peak[0] = max(peak[0], v)
        tell("listening", level=round(min(1.0, v / 0.08), 2))

    audio, spoke = listen.record(8, device=os.environ.get("MIC") or None, level=level, stop=halt.is_set)
    if peak[0] == 0:
        return tell("silent")
    tell("thinking")
    u = listen.understand(listen.transcribe(audio) if spoke else "")
    if not u["want"]:
        return tell("nothing")
    if not lib.of.get(u["animal"]):
        return tell("unknown", heard=u["want"], animals=len(lib.of))
    save(lib, u["want"], u["animal"], 0, SAID / time.strftime("%m%d_%H%M%S"))


def main():
    todo, halt = queue.Queue(), threading.Event()

    def read():
        for line in sys.stdin:
            halt.set() if line.strip() == "stop" else todo.put(line.strip())
        todo.put("end")

    threading.Thread(target=read, daemon=True).start()
    lib, warm = Library.load(), False
    while True:
        try:
            what = todo.get(timeout=IDLE)
        except queue.Empty:
            return
        try:
            if what == "end":
                return
            if what in ("warm", "listen") and not warm:
                listen.transcribe(np.zeros(listen.RATE, np.float32))
                warm = True
                tell("ready")
            if what == "listen":
                halt.clear()
                hear(lib, halt)
            if what == "another":
                last = max((d for d in SAID.iterdir() if (d / "strokes.npy").exists()), key=lambda d: (d / "strokes.npy").stat().st_mtime)
                r = json.loads((last / "request.json").read_text())
                if lib.of.get(r["animal"]):
                    save(lib, r["text"], r["animal"], r["sketch"], last)
        except Exception as e:
            traceback.print_exc()
            tell("error", error=f"{type(e).__name__}: {e}"[:200])


if __name__ == "__main__":
    main()
