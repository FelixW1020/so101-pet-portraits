#!/usr/bin/env bash
# From the finished pictures to the final scores; run again to continue after a stop.   gpu/final.sh NAME [train.py options]
# Settings (guidance, gap closing, tries) are chosen on tune.jsonl, the result is reported on test.jsonl.
set -euo pipefail
unset LD_LIBRARY_PATH; cd ~/pet/speech; P=~/venv/bin/python; O=~/pet/out; M="--style icon --size 512"; name=$1; shift
stage() { echo "$(date -u +%H:%M) $*"; }
stage unseen;    $P make.py --out $O/pictures_unseen $M --per-animal 40 --unseen
stage checking;  $P check.py $O/pictures; $P check.py $O/pictures_unseen
stage tracing;   [ -f $O/drawings/strokes.npy ] || $P trace.py pictures $O/pictures --out $O/drawings
[ -f $O/unseen/strokes.npy ] || $P trace.py pictures $O/pictures_unseen --out $O/unseen
low=$($P - $O/drawings/items.jsonl <<'PY'
import collections, json, sys
from animals import ANIMALS, UNSEEN
c = collections.Counter(json.loads(s)["animal"] for s in open(sys.argv[1])); most = max(c.values())
print(",".join(a for a in ANIMALS if a not in UNSEEN and c[a] < 0.6 * most))
PY
)
stage "extra pictures: ${low:-nobody}"
if [ -n "$low" ] && [ ! -f $O/more/strokes.npy ]; then
  $P make.py --out $O/pictures_more $M --per-animal 400 --seed 7 --animals "$low"; $P check.py $O/pictures_more; $P trace.py pictures $O/pictures_more --out $O/more
fi
D="$O/drawings $O/unseen"; [ ! -f $O/more/strokes.npy ] || D="$O/drawings $O/more $O/unseen"
stage texts;     [ -f $O/texts/test.jsonl ] || $P evaluate.py texts --data $D --out $O/texts --size 216
# The rival "trace a fresh picture", four tries. Not checked: the other methods get no such help either.
( for k in 1 2 3 4; do
    $P make.py --out $O/pictures_fresh$k $M --texts $O/texts/test.jsonl --seed $k
    [ -f $O/fresh$k/strokes.npy ] || $P trace.py pictures $O/pictures_fresh$k --out $O/fresh$k
  done ) > ~/fresh.log 2>&1 & fresh=$!
stage training $name;  $P train.py --warm $O/doodles --data $D --out $O/$name --resume "$@"
stage choosing;  $P evaluate.py score --texts $O/texts/tune.jsonl --ckpt $O/$name/best.pt --guidance 1.5 2 3 4 --join 0 6 --tries 1 8 --out $O/${name}_tune
$P - $O/${name}_tune/scores.json $O/$name/best.json <<'PY'
import json, re, sys
s = json.load(open(sys.argv[1]))["summary"]["seen animal, new description"]
name = max((m for m in s if m.startswith("model")), key=lambda m: s[m]["right"])
pick = lambda word, other: float((re.search(word + r" ([0-9.]+)", name) or [0, other])[1])
best = dict(guidance=pick("guidance", 1), join=pick("join", 0), tries=int(pick("best of", 1)), tune=s[name]["right"])
json.dump(best, open(sys.argv[2], "w")); print("chosen:", best)
PY
wait $fresh || echo "the rival's pictures failed, see fresh.log"
set -- $($P -c "import json; b = json.load(open('$O/$name/best.json')); print(b['guidance'], b['join'], b['tries'])")
F=$(ls -d $O/fresh[1-4] | paste -sd, -)
stage "testing at guidance $1, join $2, best of $3"
$P evaluate.py score --texts $O/texts/test.jsonl --ckpt $O/$name/best.pt --guidance $1 --join $2 --tries 1 $3 --data $D --set "traced picture=$F" --out $O/${name}_test
stage all done
