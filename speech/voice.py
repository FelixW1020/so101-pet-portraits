"""The ears of the live page (live/server.js starts this at the first click and talks to it; not meant to be run by hand).

Reads one word per line:  warm     load Whisper, so that the next "listen" starts at once
                          listen   open the Mac's microphone, one sentence, find a drawing, save it like talk.py does
                          stop     end the sentence now
                          another  the next best drawing for the newest request
Answers with JSON lines: {"phase": ready | listening | thinking | done | nothing | unknown | silent | error, ...}

The microphone is open only in the phase "listening". A sentence that became a drawing is kept beside it as voice.wav, for the video (runs/ is
git-ignored); other sound is not kept. Nothing leaves the Mac. The arm is not touched here.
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
import soundfile
from scipy.signal import resample_poly

import listen
from library import Library

SAID = listen.Path(os.environ.get("SAID") or listen.Path(__file__).resolve().parent.parent / "runs/speech/said")
IDLE = 600
RATE = 48000                  # for the video; Whisper gets a third of it


def tell(phase, **more):
    print(json.dumps(dict(phase=phase, **more)), flush=True)


def save(lib, text, animal, k, folder, **more):
    """The k-th best drawing for these words. request.json first: the page looks for strokes.npy."""
    found = lib.find(text, animal, 12)
    i = found[k % len(found)]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "request.json").write_text(json.dumps(dict(text=text, animal=animal, sketch=k + 1, strokes=int(lib.n[i]), artist="Shelf", **more)))
    np.save(folder / "new.npy", lib.drawing(i))
    os.replace(folder / "new.npy", folder / "strokes.npy")
    tell("done", heard=text)


def hear(lib, halt):
    peak = [0.0]

    def level(v):
        peak[0] = max(peak[0], v)
        tell("listening", level=round(min(1.0, v / 0.08), 2))

    if os.environ.get("VOICE_FILE"):         # live/check.js: a recorded sentence instead of the microphone
        level(0.05); (sound, _), spoke = soundfile.read(os.environ["VOICE_FILE"], dtype="float32"), True
        time.sleep(len(sound) / RATE)
    else:
        sound, spoke = listen.record(8, device=os.environ.get("MIC") or None, level=level, stop=halt.is_set, rate=RATE)
    began = time.time() - len(sound) / RATE
    audio = resample_poly(sound, 1, RATE // listen.RATE).astype(np.float32)
    if peak[0] == 0:
        return tell("silent")
    tell("thinking")
    u = listen.understand(listen.transcribe(audio) if spoke else "")
    if not u["want"]:
        return tell("nothing")
    if not lib.of.get(u["animal"]):
        return tell("unknown", heard=u["want"], animals=len(lib.of))
    folder = SAID / time.strftime("%m%d_%H%M%S"); folder.mkdir(parents=True, exist_ok=True)
    soundfile.write(folder / "voice.wav", sound, RATE)
    save(lib, u["want"], u["animal"], 0, folder, voice_at=round(began, 3), voice_s=round(len(sound) / RATE, 3))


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
                    save(lib, r["text"], r["animal"], r["sketch"], last, **{k: r[k] for k in ("voice_at", "voice_s") if k in r})
        except Exception as e:
            traceback.print_exc()
            tell("error", error=f"{type(e).__name__}: {e}"[:200])


if __name__ == "__main__":
    main()
