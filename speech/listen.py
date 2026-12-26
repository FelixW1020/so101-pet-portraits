"""Speech -> a request for a drawing. Everything runs on this Mac; the sound goes nowhere else.

    .venv/bin/python listen.py                 # press Enter, speak, see what was understood
    .venv/bin/python listen.py file.wav ...    # the same from recordings
    .venv/bin/python listen.py --score         # 20 requests to read out, scored (18 is a pass)

The microphone is open only between your Enter and the end of your sentence. Sound is kept in memory and
thrown away, unless --keep DIR is given.
"""
from __future__ import annotations

import argparse
import json
import queue
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from animals import names  # noqa: E402

MODEL = "mlx-community/whisper-large-v3-turbo"
RATE = 16000
HINT = "Draw me a corgi, an axolotl, a gecko, a guinea pig, a narwhal, a capybara."  # sets the subject, so rare animals are spelled right
ASK = re.compile(r"^(?:(?:hey|hi|ok|okay|um|uh|so|now|robot|please|can you|could you|would you|will you|i want you to|i want|i would like|i'd like|"
                 r"let's|draw|sketch|make|show|give|do|me|us|a (?:drawing|picture|sketch) of|to|see)\b[\s,]*)+", re.I)
SMALL = ("a", "an", "the", "my", "our", "two", "three", "some")


def speech(loud, quiet=24):
    """From the loudness of every 1/20 s so far -> (was there speech, is it over). The quietest fifth is the room: whoever speaks
    the moment the microphone opens must not be taken for it (26 Dec: "Tiger" was)."""
    if len(loud) < 5:
        return False, False
    room, loud = 3 * float(np.percentile(loud, 20)), np.array(loud)
    if loud.max() <= max(room, 0.004):
        return False, False
    talk = np.flatnonzero(loud > max(min(room, 0.3 * loud.max()), 0.004))       # without a pause so far the quietest fifth is speech too
    return True, len(loud) - 1 - talk[-1] >= quiet


def record(seconds=10.0, quiet=1.2, device=None, level=None, stop=None, rate=RATE):
    """From now until `quiet` seconds of silence after speech, at most `seconds`, or until stop() says so. level(loudness): called 20 times a second."""
    import sounddevice as sd
    q, block = queue.Queue(), 0.05
    chunks, loud, spoke = [], [], False
    with sd.InputStream(rate, int(rate * block), device, 1, "float32", callback=lambda d, *_: q.put(d[:, 0].copy())):
        t0 = time.time()
        while time.time() - t0 < seconds:
            c = q.get(timeout=2)
            chunks.append(c)
            loud.append(float(np.sqrt((c ** 2).mean())))
            if level:
                level(loud[-1])
            spoke, over = speech(loud, round(quiet / block))
            if over or (stop and stop()):
                break
    return np.concatenate(chunks), spoke


def transcribe(audio):
    import mlx_whisper
    r = mlx_whisper.transcribe(audio, path_or_hf_repo=MODEL, language="en", initial_prompt=HINT, temperature=0.0, condition_on_previous_text=False)
    # In silence or noise Whisper makes up "Thank you." or repeats itself. Its no-speech score does not always
    # show it (0.0 for plain noise), but repeats pack very small, and invented words are ones it is unsure of.
    ok = [s["text"] for s in r["segments"] if s["no_speech_prob"] < 0.6 and s["compression_ratio"] < 2.4 and s["avg_logprob"] > -1.0]
    text = "".join(ok).strip()
    return "" if re.sub(r"[^a-z ]", "", text.lower()).strip() in ("thank you", "thanks", "you", "bye", "thanks for watching") else text


def understand(text):
    """What was said -> dict(want, animal). `animal` is None when the word is not one of the 120: the artist
    can still try, but the person should know."""
    want = re.sub(r"\s+", " ", text).strip(" .!?,").replace("’", "'")
    want = re.sub(r"[\s,]*\b(?:please|thank you|thanks|for me)$", "", want, flags=re.I).strip(" .!?,")
    want = ASK.sub("", want).strip(" .!?,")
    low = " " + re.sub(r"[^a-z' -]", " ", want.lower()).replace("-", " ") + " "
    animal = None
    for word, name in names().items():
        w = word.replace("-", " ")
        plural = {"mouse": "mice", "goose": "geese", "wolf": "wolves", "butterfly": "butterflies", "sheep": "sheep"}.get(w, w + "s")
        if f" {w} " in low or f" {plural} " in low or f" {w}'s " in low:
            animal = name
            break
    if want and want.split()[0].lower() not in SMALL:
        want = ("an " if want[0].lower() in "aeiou" else "a ") + want
    return dict(want=want[:1].lower() + want[1:], animal=animal)


SCORE = [  # what to read out, and the animal that must come back
    ("Draw me a sitting corgi with big ears", "dog"), ("A sleeping cat", "cat"), ("Can you draw a hamster eating", "hamster"),
    ("An octopus", "octopus"), ("Please draw a giraffe looking back", "giraffe"), ("A gecko climbing", "gecko"),
    ("I want an owl on a branch", "owl"), ("A running horse", "horse"), ("Draw a chubby pig", "pig"), ("A snail", "snail"),
    ("Draw a capybara", "capybara"), ("A flying bat", "bat"), ("Draw me a goat jumping", "goat"), ("A sea turtle swimming", "turtle"),
    ("A polar bear standing on its hind legs", "polar bear"), ("Can you draw an axolotl", "salamander"),
    ("A crab with big claws", "crab"), ("Draw a poodle", "dog"), ("A bee on a flower", "bee"), ("A kangaroo with a joey", "kangaroo")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--keep", help="save the recordings in this folder")
    ap.add_argument("--mic", help="part of the microphone's name (default: the Mac's choice)")
    a = ap.parse_args()
    if a.files:
        import soundfile as sf
        for f in a.files:
            x, r = sf.read(f, dtype="float32", always_2d=True)
            if r != RATE:
                raise SystemExit(f"{f} is {r} Hz, need {RATE}")
            t = time.time()
            text = transcribe(x[:, 0])
            print(json.dumps(dict(file=Path(f).name, heard=text, seconds=round(time.time() - t, 2)) | understand(text)), flush=True)
        return
    import sounddevice as sd
    print(f"Microphone: {sd.query_devices(a.mic, 'input')['name']}. Loading Whisper...", flush=True)
    transcribe(np.zeros(RATE, np.float32))
    good = 0
    for i, (line, animal) in enumerate(SCORE if a.score else [(None, None)] * 1000):
        input(f"\n{i + 1}. Press Enter, then say: {line}  " if a.score else "\nPress Enter, then speak (Ctrl-C ends)  ")
        audio, spoke = record(device=a.mic)
        if a.keep:
            import soundfile as sf
            Path(a.keep).mkdir(parents=True, exist_ok=True)
            sf.write(Path(a.keep) / f"{i + 1:02d}.wav", audio, RATE)
        u = understand(transcribe(audio) if spoke else "")
        print(f"   I heard: {u['want'] or '(nothing)'}   [animal: {u['animal'] or 'not on my list'}]")
        if a.score:
            good += u["animal"] == animal
            print(f"   {'right' if u['animal'] == animal else 'WRONG, wanted ' + animal}  ({good} of {i + 1})")
    if a.score:
        print(f"\n{good} of {len(SCORE)} understood: {'pass' if good >= 18 else 'not a pass'} (18 needed)")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
