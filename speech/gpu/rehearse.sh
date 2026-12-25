#!/usr/bin/env bash
# Runs gpu/final.sh from the picture check to the final score on the trial's pictures, to find crashes before the long run gets there.
# Draws nothing itself, so it can run beside the real thing. Its scores mean nothing: the "unseen" pictures only carry those names.
set -euo pipefail
T=~/pet/out/trial; export OUT=~/pet/out/rehearsal MAKE=true
rm -rf $OUT; mkdir -p $OUT; ln -s ~/pet/out/doodles $OUT/doodles
cp -r $T/hints_icon_512_4 $OUT/pictures; cp -r $T/hard_icon $OUT/pictures_unseen; cp -r $T/hard_few $OUT/pictures_more; for k in 1 2 3 4; do cp -r $T/hints_icon_512_4 $OUT/pictures_fresh$k; done
rm -f $OUT/pictures*/check.jsonl; cd ~/pet/speech
~/venv/bin/python - $OUT/pictures_unseen/items.jsonl <<'PY'
import json, sys
from animals import ANIMALS, UNSEEN
names = [a for a in ANIMALS if a in UNSEEN]; it = [json.loads(s) for s in open(sys.argv[1])]
for i, x in enumerate(it):
    a = names[i % len(names)]; x.update(text=x["text"].replace(x["animal"], a) + f" with a {a}", animal=a)
open(sys.argv[1], "w").write("".join(json.dumps(x) + "\n" for x in it))
PY
exec bash gpu/final.sh try --steps 300 --warm-steps 100 --save-every 100 --keep-every 100 --batch 128 --drop 0.2 --decay 0.05 --warp 1 --joint 1
