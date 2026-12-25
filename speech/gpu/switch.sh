#!/usr/bin/env bash
# Stops drawing once there are enough pictures and goes on with gpu/final.sh.    gpu/switch.sh PICTURES NAME [train.py options]
enough=$1; shift
until [ $(wc -l < ~/pet/out/pictures/items.jsonl) -ge $enough ]; do sleep 20; done
tmux kill-session -t full; tmux kill-session -t ahead; sleep 5; pkill -f "make.py --out" ; pkill -f trace.py; sleep 5
rm -f ~/pet/out/pictures/*.part
exec bash ~/pet/speech/gpu/final.sh "$@"
