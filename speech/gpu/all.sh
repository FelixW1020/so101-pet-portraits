#!/usr/bin/env bash
# Everything after the trial, in one go; run again to continue after a stop.   gpu/all.sh STYLE SIZE [DRAWINGS PER ANIMAL]
set -euo pipefail
unset LD_LIBRARY_PATH   # the machine's own CUDA libraries clash with the ones torch brings: every convolution fails
cd ~/pet/speech; P=~/venv/bin/python; M="--style $1 --size $2"
O=${OUT:-~/pet/out}; MAKE=${MAKE:-$P make.py}; FEW=${FEW:-250}   # gpu/rehearse.sh sets these, and TRAIN, to try everything on a small set
stage() { echo "$(date -u +%H:%M) $*"; }
stage pictures;  $MAKE --out $O/pictures $M --per-animal ${3:-300}
stage unseen;    $MAKE --out $O/pictures_unseen $M --per-animal 40 --unseen
stage checking;  $P check.py $O/pictures; $P check.py $O/pictures_unseen
stage tracing;   [ -f $O/drawings/strokes.npy ] || $P trace.py pictures $O/pictures --out $O/drawings
[ -f $O/unseen/strokes.npy ] || $P trace.py pictures $O/pictures_unseen --out $O/unseen
# animals that lost too many pictures get more, from other descriptions
low=$($P - $O/drawings/items.jsonl $FEW <<'PY'
import collections, json, sys
from animals import ANIMALS, UNSEEN
c = collections.Counter(json.loads(s)["animal"] for s in open(sys.argv[1]))
print(",".join(a for a in ANIMALS if a not in UNSEEN and c[a] < int(sys.argv[2])))
PY
)
stage "topping up: ${low:-nobody}"
if [ -n "$low" ] && [ ! -f $O/more/strokes.npy ]; then
  $MAKE --out $O/pictures_more $M --per-animal 400 --seed 7 --animals "$low"; $P check.py $O/pictures_more; $P trace.py pictures $O/pictures_more --out $O/more
fi
D="$O/drawings $O/unseen"; [ ! -f $O/more/strokes.npy ] || D="$O/drawings $O/more $O/unseen"
$P trace.py sheet $O/drawings --out $O/drawings.png --n 60 --columns 8
stage texts;     [ -f $O/texts/test.jsonl ] || $P evaluate.py texts --data $D --out $O/texts
stage training;  $P train.py --warm $O/doodles --data $D --out $O/artist --resume ${TRAIN:-}
stage rival;     $MAKE --out $O/pictures_fresh $M --texts $O/texts/test.jsonl --seed 1
# not checked: throwing away its bad pictures would be help the other methods do not get
[ -f $O/fresh/strokes.npy ] || $P trace.py pictures $O/pictures_fresh --out $O/fresh
stage guidance;  $P evaluate.py score --texts $O/texts/tune.jsonl --ckpt $O/artist/best.pt --guidance 1 1.5 2 3 4 --out $O/tune
best=$($P -c "
import json
s = json.load(open('$O/tune/scores.json'))['summary']['seen animal, new description']
print(max((v['right'], -float(k.split()[-1])) for k, v in s.items() if k.startswith('model'))[1] * -1)")
echo "{\"guidance\": $best}" > $O/artist/best.json
stage "score at guidance $best"
$P evaluate.py score --texts $O/texts/test.jsonl --ckpt $O/artist/best.pt --guidance $best --data $D --set "traced picture=$O/fresh" --out $O/test
stage all done
