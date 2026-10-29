#!/usr/bin/env bash
# The paper's ablation harness and N-sweep with training/train.py on one node with 8 GPUs (batch 8, one view per GPU).
# From the published stage-2 checkpoint: 3,000 steps at 256 px with the arm's model options (as stage 3 of
# scripts/train.sh), then 33,000 steps at 512 px whose last 3,000 decay the learning rate. Every arm trains on the
# 1,000 objects of paper/splits/n1000.json and differs from its recipe in one thing. The N-sweep arms change the
# training objects. The training directories are built under data/ablations/ from data/train. Rerun to resume.
#
#   ARM=full paper/ablations/harness.sh
#
# The final recipe (dense cross-attention, projected footprint on the keys), Table tab:ablations:
#   full           all changes
#   no_footprint   without the projected footprint
#   no_rope2d      without the 2-D RoPE of projected positions
#   patch8         8 x 8 patches (and no ray-embedding upsampling)
#   windowed       windowed cross-attention (each tile of patches sees only the Gaussians that reach it)
#   no_eps2d       the footprint without gsplat's 0.3 px^2 term
#   values         the footprint on the values as well as the keys
#   seed1          all changes, a second run (--seed 1)
# The recipe before the footprint (windowed cross-attention, no footprint), sections exp_scaling and exp_gap:
#   pre            all changes before the footprint (also N = 1,000 of the N-sweep)
#   pre_no_rope2d  the same without the 2-D RoPE (the full-scale pair with DATA=data/train, see below)
#   raster_target  trained on gsplat renders of its own pruned input instead of the full-splat renders
#   n1 n10 n100    N-sweep: 1, 10 or 100 objects, repeated to 1,000 entries per epoch
#   all            N-sweep: all 26,820 training objects
#
# Then: python -m paper.eval.ckpt_eval --checkpoint checkpoints/paper/$ARM/main/step_33000.pt --train_objects <the
# arm's paper/splits/n*.json> (no --train_objects for ARM=all). GPUS, R_STEPS, STEPS and DECAY change the schedule
# (a smoke test, or the full-scale pair with DATA=data/train STEPS=104000 DECAY=10000), OUT the checkpoint directory.
set -euo pipefail
: "${ARM:?ARM=full|no_footprint|no_rope2d|patch8|windowed|no_eps2d|values|seed1|pre|pre_no_rope2d|raster_target|n1|n10|n100|all}"
BASE=${BASE:-shahafvl/gaussianformer-256px}
GPUS=${GPUS:-8}
R_STEPS=${R_STEPS:-3000}
STEPS=${STEPS:-33000}
DECAY=${DECAY:-3000}
OUT=${OUT:-checkpoints/paper/$ARM}
A=data/ablations
EXTRA=()

FINAL=(proj_rope_2d=true patch_size=4 ray_embed_patch=8 xattn_window=0 cov_key_embed=true view_bf16=true
       view_grad_checkpoint=true)
PRE=(proj_rope_2d=true patch_size=4 ray_embed_patch=8 xattn_window=8 view_bf16=true view_grad_checkpoint=true)
case $ARM in
  full)          CFG=("${FINAL[@]}") ;;
  no_footprint)  CFG=("${FINAL[@]}" cov_key_embed=false) ;;
  no_rope2d)     CFG=("${FINAL[@]}" proj_rope_2d=false) ;;
  patch8)        CFG=(proj_rope_2d=true patch_size=8 xattn_window=0 cov_key_embed=true view_bf16=true
                      view_grad_checkpoint=true) ;;
  windowed)      CFG=("${FINAL[@]}" xattn_window=8) ;;
  no_eps2d)      CFG=("${FINAL[@]}" cov_key_eps2d=0) ;;
  values)        CFG=("${FINAL[@]}" cov_key_values=true) ;;
  seed1)         CFG=("${FINAL[@]}"); EXTRA=(--seed 1) ;;
  pre|raster_target|n1|n10|n100|all) CFG=("${PRE[@]}") ;;
  pre_no_rope2d) CFG=("${PRE[@]}" proj_rope_2d=false) ;;
  *) echo "unknown ARM=$ARM" >&2; exit 1 ;;
esac

# Validation: the 100 validation objects at distance 1.7 (14 views each).
python -m paper.data.make_subset --data data/val --objects data/splits/val100.json --epoch 0 --views 0-13 \
    --out $A/val100_r17
if [[ -z ${DATA:-} ]]; then  # DATA=<training directory> replaces the arm's objects (the full-scale runs: data/train)
  case $ARM in
    n1|n10|n100) DATA=$A/$ARM
                 python -m paper.data.make_subset --data data/train --objects paper/splits/$ARM.json --out "$DATA" ;;
    all) DATA=data/train ;;
    *) DATA=$A/n1000
       python -m paper.data.make_subset --data data/train --objects paper/splits/n1000.json --out "$DATA" ;;
  esac
  if [[ $ARM == raster_target ]]; then
    DATA=$A/raster_target
    python -m paper.data.raster_targets --data $A/n1000 --out "$DATA"
  fi
fi

RUN=(torchrun --standalone --nproc_per_node="$GPUS" -m training.train --data "$DATA" --val_data $A/val100_r17
     "${EXTRA[@]}")
if [[ ! -f $OUT/r/step_$R_STEPS.pt ]]; then
  # The new options, at 256 px with log-L1 only (scripts/train.sh stage 3).
  "${RUN[@]}" --init "$BASE" --model_cfg "${CFG[@]}" --save_dir "$OUT/r" --resolution 256 --steps "$R_STEPS" \
      --warmup_steps $((R_STEPS / 30 + 1)) --decay_steps $((R_STEPS / 3)) --save_every $((R_STEPS / 3)) \
      --lpips_weight 0
fi
# 512 px with log-L1 + LPIPS (scripts/train.sh stage 4), shorter.
"${RUN[@]}" --init "$OUT/r/step_$R_STEPS.pt" --save_dir "$OUT/main" --steps "$STEPS" --decay_steps "$DECAY"
