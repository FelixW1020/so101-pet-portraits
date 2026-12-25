#!/usr/bin/env bash
# Everything after the trial, in one go; run again to continue after a stop.   gpu/all.sh STYLE SIZE [DRAWINGS PER ANIMAL]
set -euo pipefail
unset LD_LIBRARY_PATH   # the machine's own CUDA libraries clash with the ones torch brings: every convolution fails
cd ~/pet/speech; P=~/venv/bin/python; O=~/pet/out; M="--style $1 --size $2"
stage() { echo "$(date -u +%H:%M) $*"; }
stage pictures;  $P make.py --out $O/pictures $M --per-animal ${3:-300}
stage unseen;    $P make.py --out $O/pictures_unseen $M --per-animal 40 --unseen
stage checking;  $P check.py $O/pictures; $P check.py $O/pictures_unseen
stage tracing;   [ -f $O/drawings/strokes.npy ] || $P trace.py pictures $O/pictures --out $O/drawings
[ -f $O/unseen/strokes.npy ] || $P trace.py pictures $O/pictures_unseen --out $O/unseen
$P trace.py sheet $O/drawings --out $O/drawings.png --n 60 --columns 8
stage texts;     [ -f $O/texts/test.jsonl ] || $P evaluate.py texts --data $O/drawings $O/unseen --out $O/texts
stage training;  $P train.py --warm $O/doodles --data $O/drawings $O/unseen --out $O/artist --resume
stage rival;     $P make.py --out $O/pictures_fresh $M --texts $O/texts/test.jsonl --seed 1
# not checked: throwing away its bad pictures would be help the other methods do not get
[ -f $O/fresh/strokes.npy ] || $P trace.py pictures $O/pictures_fresh --out $O/fresh
stage guidance;  $P evaluate.py score --texts $O/texts/tune.jsonl --ckpt $O/artist/best.pt --guidance 1 1.5 2 3 4 --out $O/tune
best=$($P -c "
import json
s = json.load(open('$O/tune/scores.json'))['summary']['seen animal, new description']
print(max((v['right'], -float(k.split()[-1])) for k, v in s.items() if k.startswith('model'))[1] * -1)")
echo "{\"guidance\": $best}" > $O/artist/best.json
stage "score at guidance $best"
$P evaluate.py score --texts $O/texts/test.jsonl --ckpt $O/artist/best.pt --guidance $best --data $O/drawings $O/unseen --set "traced picture=$O/fresh" --out $O/test
stage all done
