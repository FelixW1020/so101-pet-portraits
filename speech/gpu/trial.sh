#!/usr/bin/env bash
# The trial, about half an hour: 10 animals, three prompt wordings, two picture sizes. Look at the sheets before gpu/all.sh.
set -euo pipefail
unset LD_LIBRARY_PATH   # the machine's own CUDA libraries clash with the ones torch brings: every convolution fails
cd ~/pet/speech; P=~/venv/bin/python; O=~/pet/out
$P test_train.py | grep "ok  \|FAIL\|passed"
for c in few:512 icon:512 pen:512 few:768; do
  d=$O/trial/${c/:/_}
  $P make.py --out $d/pictures --animals "dog,cat,hamster,horse,owl,goldfish,octopus,snake,butterfly,giraffe" --per-animal 10 --style ${c%:*} --size ${c#*:} | tail -1
  $P trace.py pictures $d/pictures --out $d/set
  $P trace.py sheet $d/pictures --out $d/sheet.png --n 30 --columns 3
done
$P train.py --warm $O/doodles --steps 300 --save-every 300 --out $O/trial/smoke | tail -4   # does training run on this GPU, and how fast
echo trial done
