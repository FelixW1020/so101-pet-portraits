"""Which weights and settings? The rule, fixed on 25 Dec at 5:00 before the final training: among all that score within 2 points of the
best on tune.jsonl (seen animals, new descriptions), the one with the fewest loose line ends. test.jsonl is not looked at.

    python choose.py OUT.json NAME=SCORES.json ...
"""
import json
import re
import sys

rows = []
for arg in sys.argv[2:]:
    name, _, file = arg.partition("=")
    for m, r in json.load(open(file))["summary"]["seen animal, new description"].items():
        if m.startswith("model"):
            pick = lambda word, other: float((re.search(word + r" ([0-9.]+)", m) or [0, other])[1])
            rows.append(dict(weights=name, guidance=pick("guidance", 1), join=pick("join", 0), tries=int(pick("best of", 1)), tune=r["right"], loose=r["loose"]))
top = max(r["tune"] for r in rows)
best = min((r for r in rows if r["tune"] >= top - 0.02), key=lambda r: r["loose"])
for r in sorted(rows, key=lambda r: -r["tune"])[:12]:
    print("  ", r, "<- chosen" if r is best else "")
json.dump(best, open(sys.argv[1], "w"))
print("chosen:", best)
