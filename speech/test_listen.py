"""listen.py without a microphone: the text rules, and Whisper on the Mac's own computer voices.
A computer voice is clearer than a person, so this is only a first check; `listen.py --score` is the real one."""
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from listen import RATE, SCORE, transcribe, understand  # noqa: E402

RULES = {
    "Draw me a sitting corgi with big ears.": ("a sitting corgi with big ears", "dog"), "Can you draw an owl, please?": ("an owl", "owl"),
    "Okay, um, a cat": ("a cat", "cat"), "polar bear": ("a polar bear", "polar bear"), "I want a picture of a red panda": ("a red panda", "red panda"),
    "Draw two mice": ("two mice", "mouse"), "Draw a unicorn": ("a unicorn", None), "": ("", None), "Drawing": ("a drawing", None),
    "Draw a catfish": ("a catfish", None), "draw my dog": ("my dog", "dog"), "A lop-eared rabbit": ("a lop-eared rabbit", "rabbit"),
    "Show me a seahorse": ("a seahorse", "seahorse"), "Doodle bug": ("a Doodle bug", None)}


class FakeMic:
    """Plays an array into record() at real speed, in place of sounddevice.InputStream."""
    sound = None

    def __init__(self, rate, block, device, channels, dtype, callback):
        self.block, self.back, self.on = block, callback, True

    def __enter__(self):
        def play():
            for i in range(0, len(self.sound) - self.block, self.block):
                if not self.on:
                    return
                self.back(self.sound[i:i + self.block, None])
                time.sleep(self.block / RATE)
        threading.Thread(target=play, daemon=True).start()

    def __exit__(self, *_):
        self.on = False


def test_record():
    """It must wait for the first word, bridge a short pause, stop after the sentence, and give up on silence."""
    import sounddevice
    import soundfile as sf
    from listen import record
    real, sounddevice.InputStream = sounddevice.InputStream, FakeMic
    rng, voice = np.random.default_rng(1), sf.read(Path(__file__).resolve().parents[1] / "runs/speech/tts/00.wav", dtype="float32")[0]
    hush = lambda s: np.zeros(int(s * RATE), np.float32)
    full = np.concatenate([hush(1.5), voice[:len(voice) // 2], hush(0.6), voice[len(voice) // 2:], hush(6)])
    FakeMic.sound = full + 0.001 * rng.standard_normal(len(full)).astype(np.float32)
    x, spoke = record()
    extra = len(x) / RATE - (1.5 + len(voice) / RATE + 0.6)
    FakeMic.sound = 0.001 * rng.standard_normal(12 * RATE).astype(np.float32)
    _, quiet_spoke = record(seconds=3)
    sounddevice.InputStream = real
    ok = spoke and not quiet_spoke and 0.3 < extra < 2.0
    print(f"recording: {'pass' if ok else 'FAIL'} (stopped {extra:.1f} s after the last word, silence counted as speech: {quiet_spoke})")
    return ok


def main():
    bad = [(k, understand(k)) for k, v in RULES.items() if (understand(k)["want"].lower(), understand(k)["animal"]) != (v[0].lower(), v[1])]
    print(f"text rules: {len(RULES) - len(bad)} of {len(RULES)} pass", *bad, sep="\n  ")
    out = Path(__file__).resolve().parents[1] / "runs/speech/tts"
    out.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    voices, good, took = ["Samantha", "Daniel", "Karen", "Moira", "Rishi", "Tessa"], 0, []
    rng = np.random.default_rng(0)
    for i, (line, animal) in enumerate(SCORE):
        f = out / f"{i:02d}.wav"
        if not f.exists():
            subprocess.run(["say", "-v", voices[i % 6], "-o", str(f), f"--data-format=LEI16@{RATE}", line], check=True)
        x = sf.read(f, dtype="float32")[0]
        x = x + 0.02 * rng.standard_normal(len(x)).astype(np.float32)  # a noisy room
        t = time.time()
        text = transcribe(x)
        took.append(time.time() - t)
        u = understand(text)
        good += u["animal"] == animal
        if u["animal"] != animal:
            print(f"  WRONG  {voices[i % 6]}: {line!r} -> {text!r} -> {u}")
    print(f"computer voices with noise: {good} of {len(SCORE)}, {np.median(took[1:]):.2f} s each")
    made_up = [transcribe(x.astype(np.float32)) for x in (np.zeros(3 * RATE), 0.02 * rng.standard_normal(3 * RATE), 0.005 * rng.standard_normal(5 * RATE),
                                                          0.05 * np.sin(np.arange(3 * RATE) * 2 * np.pi * 120 / RATE))]
    print("silence, loud noise, soft noise, hum give:", made_up)
    heard = test_record()
    return heard and not bad and good >= 18 and not any(made_up)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
