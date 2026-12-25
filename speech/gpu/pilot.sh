#!/usr/bin/env bash
# An early, shorter training on the first pictures, beside gpu/all.sh while it still draws: does the artist learn at all, and what
# should change before the real training?      gpu/pilot.sh LOTS_OF_1000 NAME [train.py options]
set -euo pipefail
unset LD_LIBRARY_PATH; cd ~/pet/speech; P=~/venv/bin/python; O=~/pet/out; W=$O/pilot; lots=$1; name=$2; shift 2; mkdir -p $W
until grep -qE "^($(seq -s'|' $lots 60)) lots done" ~/ahead.log; do sleep 30; done
[ -f $W/drawings/strokes.npy ] || nice $P trace.py pictures $O/pictures --out $W/drawings --workers 3
[ -f $W/texts/tune.jsonl ] || $P evaluate.py texts --data $W/drawings --out $W/texts --size 216
$P - $W/texts/tune.jsonl <<'PY'
import json, sys
from animals import UNSEEN, descriptions
it = [json.loads(s) for s in open(sys.argv[1])]
if not any(x["animal"] in UNSEEN for x in it):   # the unseen animals have no pictures yet; the judge needs only the words
    open(sys.argv[1], "a").write("".join(json.dumps(dict(animal=a, text=t, source="flux", id=f"{i}_{a}")) + "\n" for a in sorted(UNSEEN) for i, t in enumerate(descriptions(a, 12, 0))))
PY
$P train.py --warm $O/doodles --data $W/drawings --out $W/$name "$@"
$P evaluate.py score --texts $W/texts/tune.jsonl --ckpt $W/$name/best.pt --guidance 1 2 3 4 6 --data $W/drawings --out $W/${name}_tune
echo "pilot done"
