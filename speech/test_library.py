"""Checks library.py on made-up drawings: storage, matching by words, animals without drawings.   python test_library.py"""
import json
import tempfile
from pathlib import Path

import numpy as np

from library import Library, build, words

bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", name)


check("one form for sleeping, asleep, sleeps", words("a sleeping corgi") == words("a corgi asleep") == words("the corgi sleeps"))
check("one form for running, runs", words("a running horse") == words("a horse runs"))
with tempfile.TemporaryDirectory() as t:
    root, rng = Path(t) / "made_up", np.random.default_rng(0)
    root.mkdir()
    texts = ["a cute dog", "a cute dog sitting", "an old dog sleeping with big ears", "a dog", "a horse running", "a horse"]
    ctrl, n = rng.uniform(-0.5, 1.5, (6, 32, 4, 2)).astype(np.float32), np.array([5, 32, 7, 9, 12, 3])      # control points do leave the page
    np.save(root / "strokes.npy", ctrl)
    np.save(root / "n.npy", n)
    (root / "items.jsonl").write_text("".join(json.dumps(dict(id=i, animal="horse" if "horse" in x else "dog", text=x)) + "\n" for i, x in enumerate(texts)))
    build([root], None, Path(t) / "l.npz")
    lib = Library.load(Path(t) / "l.npz")
    where = {x["text"]: i for i, x in enumerate(lib.items)}
    check("strokes come back as they went in, also outside the page", all(np.abs(lib.drawing(where[x]) - ctrl[i, : n[i]]).max() < 1e-4 for i, x in enumerate(texts) if x in where))
    check("the pose counts more than the mood", lib.items[lib.find("a cute sleeping dog", "dog", 1)[0]]["text"] == texts[2])
    check("a plain request gets the plain drawing", lib.items[lib.find("a dog", "dog", 1)[0]]["text"] == "a dog")
    check("only the animal asked for", all(lib.items[i]["animal"] == "dog" for i in lib.find("a running dog", "dog", 8)))
    check("nothing for an animal without drawings", lib.find("a leopard", "leopard") == [] and lib.find("a unicorn", None) == [])
    np.save(root / "strokes.npy", ctrl * 3)
    try:
        build([root], None, Path(t) / "l.npz")
        check("numbers too large to store are refused", False)
    except SystemExit:
        check("numbers too large to store are refused", True)
print(bad, "failed")
raise SystemExit(bool(bad))
