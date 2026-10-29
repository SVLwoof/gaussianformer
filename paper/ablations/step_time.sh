#!/usr/bin/env bash
# Time per training step and peak GPU memory of the harness arms at 512 px on one GPU: 400 steps of training/train.py
# from each arm's 256 px checkpoint (paper/ablations/harness.sh), in a scratch directory that is deleted afterwards.
# The trainer prints the mean time of every 100 steps, and the time per step is the mean of its lines at steps 300
# and 400. Peak memory is the largest nvidia-smi reading during the run, so the machine should show one GPU.
#
#   paper/ablations/step_time.sh            (ARMS="pre no_footprint" by default: windowed and dense cross-attention)
set -euo pipefail
ARMS=${ARMS:-pre no_footprint}
TMP=$(mktemp -d)
# two validation objects (validation runs once, at the end)
python -c "import json; print(json.load(open('data/splits/val100.json'))[:2])" > "$TMP/val.json"
nvidia-smi --query-gpu=name --format=csv,noheader | head -1
for arm in $ARMS; do
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$TMP/$arm.mem" &
  SMI=$!
  echo "== $arm"
  torchrun --standalone --nproc_per_node=1 -m training.train --data data/ablations/n1000 \
      --val_data data/ablations/val100_r17 --val_objects "$TMP/val.json" \
      --init "checkpoints/paper/$arm/r/step_3000.pt" --save_dir "$TMP/$arm" --steps 400 --save_every 100000 2>&1 \
      | grep -E "^step (300|400): loss"
  kill $SMI
  echo "$arm peak MiB: $(sort -n "$TMP/$arm.mem" | tail -1)"
done
rm -rf "$TMP"
