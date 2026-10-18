#!/usr/bin/env bash
# The paper's stage ablation with training/train.py on one node with 8 GPUs: the first two stages, 50,000 steps each
# at 256 px on all 26,820 training objects, with the data of the released model's early stages (the 14 views at
# distance 1.7, log-L1 only, no background weighting). All arms end with a 5,000-step cosine decay. Rerun to resume.
#
#   ARM=two_stage paper/ablations/stages.sh
#
#   two_stage   RenderFormer's weights, the Gaussian input layer alone for 5,000 steps (lr 1e-3), then the whole
#               model for 45,000 (the released recipe)
#   joint       RenderFormer's weights, the whole model for 50,000 steps
#   scratch     random weights (paper/ablations/scratch_init.py), the whole model for 50,000 steps
#   scratch_lr  as scratch with a 4x learning rate (2e-4)
#
# Then: python -m paper.eval.stage_eval two_stage=checkpoints/paper/stages/two_stage/step_45000.pt
#   joint=checkpoints/paper/stages/joint/step_50000.pt scratch=checkpoints/paper/stages/scratch/step_50000.pt
#   scratch_lr=checkpoints/paper/stages/scratch_lr/step_50000.pt
set -euo pipefail
: "${ARM:?ARM=two_stage|joint|scratch|scratch_lr}"
GPUS=${GPUS:-8}
OUT=${OUT:-checkpoints/paper/stages}
A=data/ablations

python -m paper.data.make_subset --data data/train --epoch 0 --views 0-13 --out $A/train_r17
python -m paper.data.make_subset --data data/val --objects data/splits/val100.json --epoch 0 --views 0-13 \
    --out $A/val100_r17
RUN=(torchrun --standalone --nproc_per_node="$GPUS" -m training.train --data $A/train_r17 --val_data $A/val100_r17
     --resolution 256 --lpips_weight 0 --bg_weight 1 --save_every 2000)
case $ARM in
  two_stage)
    [[ -f $OUT/two_stage_1/step_5000.pt ]] || "${RUN[@]}" --init renderformer --head_only --save_dir "$OUT/two_stage_1" \
        --steps 5000 --decay_steps 5000 --lr 1e-3
    "${RUN[@]}" --init "$OUT/two_stage_1/step_5000.pt" --save_dir "$OUT/two_stage" --steps 45000 --decay_steps 5000 ;;
  joint)
    "${RUN[@]}" --init renderformer --save_dir "$OUT/joint" --steps 50000 --decay_steps 5000 ;;
  scratch|scratch_lr)
    [[ -f $OUT/scratch_init.pt ]] || python -m paper.ablations.scratch_init --out "$OUT/scratch_init.pt"
    LR=(); [[ $ARM == scratch_lr ]] && LR=(--lr 2e-4)
    "${RUN[@]}" --init "$OUT/scratch_init.pt" --save_dir "$OUT/$ARM" --steps 50000 --decay_steps 5000 "${LR[@]}" ;;
  *) echo "unknown ARM=$ARM" >&2; exit 1 ;;
esac
