#!/usr/bin/env bash
# From the finished pictures to the final scores; run again to continue after a stop.   gpu/final.sh NAME [train.py options]
# Settings (guidance, gap closing, tries) are chosen on tune.jsonl, the result is reported on test.jsonl.
set -euo pipefail
unset LD_LIBRARY_PATH; cd ~/pet/speech; P=~/venv/bin/python; M="--style icon --size 512"; name=$1; shift
O=${OUT:-~/pet/out}; MAKE=${MAKE:-$P make.py}   # gpu/rehearse.sh sets these
stage() { echo "$(date -u +%H:%M) $*"; }
stage unseen;    $MAKE --out $O/pictures_unseen $M --per-animal 40 --unseen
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
  $MAKE --out $O/pictures_more $M --per-animal 400 --seed 7 --animals "$low"; $P check.py $O/pictures_more; $P trace.py pictures $O/pictures_more --out $O/more
fi
D="$O/drawings $O/unseen"; [ ! -f $O/more/strokes.npy ] || D="$O/drawings $O/more $O/unseen"
stage texts;     [ -f $O/texts/test.jsonl ] || $P evaluate.py texts --data $D --out $O/texts --size 216
# The rival "trace a fresh picture", four tries. Not checked: the other methods get no such help either.
( for k in 1 2 3 4; do
    $MAKE --out $O/pictures_fresh$k $M --texts $O/texts/test.jsonl --seed $k
    [ -f $O/fresh$k/strokes.npy ] || $P trace.py pictures $O/pictures_fresh$k --out $O/fresh$k
  done ) > $O/fresh.log 2>&1 & fresh=$!
stage training $name;  $P train.py --warm $O/doodles --data $D --out $O/$name --resume "$@"
stage choosing
$P -c "
import json
from animals import UNSEEN
print(*(s.strip() for s in open('$O/texts/tune.jsonl') if json.loads(s)['animal'] not in UNSEEN), sep='\n')" > $O/texts/tune_seen.jsonl
all=()
for w in $(cd $O/$name && ls best.pt step_*.pt | tail -6); do
  [ -f $O/${name}_tune/$w/scores.json ] || $P evaluate.py score --texts $O/texts/tune_seen.jsonl --ckpt $O/$name/$w --guidance 2 3 --join 0 6 --tries 1 8 --out $O/${name}_tune/$w | grep "guidance"
  all+=("$w=$O/${name}_tune/$w/scores.json")
done
$P choose.py $O/$name/best.json "${all[@]}"
wait $fresh || echo "the rival's pictures failed, see $O/fresh.log"
set -- $($P -c "import json; b = json.load(open('$O/$name/best.json')); print(b['guidance'], b['join'], b['tries'], b['weights'])")
F=$(ls -d $O/fresh[1-4] | paste -sd, -)
stage "testing $4 at guidance $1, join $2, best of $3"
$P evaluate.py score --texts $O/texts/test.jsonl --ckpt $O/$name/$4 --guidance $1 --join $2 --tries $([ $3 = 1 ] || echo 1) $3 --data $D --set "traced picture=$F" --out $O/${name}_test
stage all done
