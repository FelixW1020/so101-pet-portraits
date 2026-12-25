#!/usr/bin/env bash
# Beside gpu/all.sh while it draws: check and trace the pictures so far, on processors that would otherwise idle.
unset LD_LIBRARY_PATH; cd ~/pet/speech; P=~/venv/bin/python; O=~/pet/out
while [ ! -s $O/pictures_unseen/items.jsonl ]; do
  if [ $(($(wc -l < $O/pictures/items.jsonl) / 1000)) -gt "${done:-0}" ]; then
    done=$(($(wc -l < $O/pictures/items.jsonl) / 1000)); date -u +%H:%M
    nice $P check.py $O/pictures 2>/dev/null | tail -1; nice $P trace.py pictures $O/pictures --out none --workers 3 --ahead
  fi
  sleep 60
done
echo "the pictures are finished"
