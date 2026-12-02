#!/bin/bash
set -eu
cd /root/cloud-storage/A2-kodak24
export VAA_CODE_ROOT=/root/cloud-storage/kodak-style-routes-20261127/full24_baseline
export PYTHONPATH="$VAA_CODE_ROOT"
for n in 01 02 04 05 06 07 08 09 10 11 12 14 15 16 17 18 19 20 21 22 24; do
 s=kodim$n
 read w h < <(python -c 'import json,sys;r=next(r for r in json.load(open("received/manifest.json"))["sources"] if r["id"]==sys.argv[1]);print(r["width"],r["height"])' "$s")
 python -u receiver.py --input received --out outputs --sources "$s" --width "$w" --height "$h" --native-cfg --cfg 4 --sigma 1 --steps 30 --content-gain 1 --style-gain 1 --style-text --controls none --seed 42 --resume
 tar -cf "$s.partial" "outputs/$s"; mv "$s.partial" "$s.tar"
done
echo 0 > native.exit
