# Reproducing the paper

Every table and figure of the paper comes from a command below. Run the commands from the repository root in its
environment: `uv sync`, then prefix each command with `uv run` or activate `.venv`. The evaluation scripts use the
final model `shahafvl/gaussianformer-v22` unless `--model` names another Hugging Face ID, a local model directory or
a `.pt` checkpoint of `training/train.py`. Most take `--limit N` to run on the first N objects only.

The expected numbers are the paper's. Every model number is measured in bf16, the training precision and the
pipeline's default. The numbers below were reproduced with this package on NVIDIA L40S and A40 GPUs, torch 2.9.1 and
gsplat 1.5.3; single views change by a few hundredths of a dB with the GPU type, means over objects by about 0.01 dB.
Three steps draw random numbers: the fine-tune of a splat pruned again (`gaussianformer.splat.prune`, used by the
input-size rows and the real captures), the training of the real-capture splats, and the training runs. Numbers that
depend on them vary in the last digits.

## Setup

```bash
scripts/prepare_data.sh                         # data/train, data/val: inputs and ground truth, 28 views per object
python -m paper.data.full_splats --objects data/splits/heldout300.json   # data/val/full_h5s: full splats
python -m paper.data.full_splats --objects paper/splits/fresh300.json
for scene in bonsai counter garden kitchen; do  # real captures from Mip-NeRF 360 (images CC BY 4.0)
  python -m paper.real.fetch_mipnerf360 --scene $scene --out data/mipnerf360
  python -m paper.real.train_3dgs --scene data/mipnerf360/$scene --out data/mipnerf360/${scene}_splat
done
```

The full splats are needed for masked PSNR and by the scripts that render new cameras (generalization, camera path,
teaser, input size). `fetch_mipnerf360.py` downloads only the COLMAP model and the 4x downsampled images of a scene
out of the 12.5 GB archive; `train_3dgs.py` trains a splat with gsplat, the standard 3DGS recipe and view-independent
color, in 5 to 15 minutes per scene on one GPU.

Object lists: `paper/splits/fresh300.json` (the fresh held-out objects of the main result, drawn at random from the
validation objects that were not used during development), `data/splits/heldout300.json` (the development held-out
objects), `data/splits/train300.json` (training objects), and `paper/splits/n*.json` (the harness and N-sweep).

The training runs use `training/train.py` on 8 GPUs and build their training directories (symbolic links into
`data/train` and `data/val`) under `data/ablations/`. `paper/ablations/harness.sh` lists its arms.

## Paper items

"Ours" is the final model, "gsplat" is gsplat on the same pruned 20k-Gaussian input, and every PSNR is in dB on the
evaluation crop against the unpruned render, unless stated otherwise.

| Paper item | Command | Expected |
|---|---|---|
| `tab:main`, fresh held-out rows | `python -m paper.eval.metrics --objects paper/splits/fresh300.json --full data/val/full_h5s --out fresh300.jsonl` | Ours 38.36 (4 views) / 38.08 (28 views) / masked 32.68 / SSIM 0.9814 / LPIPS 0.0113; gsplat 44.97 / 44.02 / 39.19 / 0.9954 / 0.0046. By distance 1.15 / 1.7 / 2.45: Ours 38.47 / 38.38 / 37.08, gsplat 42.39 / 45.14 / 43.39. Against gsplat on its own input (4 views) 38.66 |
| `tab:main`, development held-out row | the same with `--objects data/splits/heldout300.json` | 38.36 / 38.02 / 32.66 / 0.9802 / 0.0116 |
| `tab:main`, training-object rows | `python -m paper.eval.metrics --data data/train --objects data/splits/train300.json --out train300.jsonl` | Ours 38.55 / 38.25 / SSIM 0.9821 / LPIPS 0.0108; gsplat 45.01 / 44.12 / 0.9954 / 0.0046 |
| `tab:main`, without the footprint, and `tab:fullscale` | the two commands above with `--model shahafvl/gaussianformer-v21` | fresh 36.87 / 36.67 / 31.34 / 0.9779 / 0.0140, training objects 36.86 (28 views). Gain of the footprint 1.40 dB (95% interval 1.33 to 1.48) on the fresh objects, every one of the 300 better, and 1.39 dB on the training objects |
| `fig:qualitative` | `python -m paper.eval.tiles --objects 1149,640,225 --out figures/qualitative` | view 0: Ours 34.48, 39.48 and 41.72, gsplat 39.70, 45.51 and 45.68. In the rows of `fresh300.jsonl` these objects rank 31st, 149th and 271st of 300 by Ours over the 4 views at distance 1.7 |
| `fig:failures` | `python -m paper.eval.tiles --rows fresh300.jsonl --worst 4 --out figures/failures` | objects 980, 193, 426 (view 7 each) and 773 (view 0): Ours 25.36, 27.15, 29.12 and 28.45, gsplat 37.91, 40.02, 38.56 and 40.44 |
| `fig:teaser` | `python -m paper.eval.teaser --out figures/teaser` | picks 99 (view 0) 40.76, 244 (0) 39.06, 1545 (0) 40.13, 1392 (5) 38.91, 1022 (0) 38.44, 631 (5) 40.50; zoom of 631 at rows 15, columns 155, 34.84 dB. The 50 candidates and the six picks were chosen by eye |
| `fig:histogram` | `python -m paper.eval.histogram --rows fresh300.jsonl --out figures/data/heldout_hist.dat` | Ours 26.4 to 44.8 dB with a median of 38.2, gsplat 36.4 to 49.3 |
| `tab:cost` | `python -m paper.eval.cost` (L40S) | 194.89M parameters. For 1, 4 and 14 views per call: 274, 687 and 2,026 ms, peak memory 2.82, 7.69 and 13.01 GB, gsplat 0.58, 0.75 and 1.14 ms. Scene encoder 150 ms, view decoder 123 ms for one view |
| `tab:scaling` | `python -m paper.eval.memory_scaling --ply data/mipnerf360/garden_splat/splat.ply` (L40S) | for 20k, 40k, 80k, 160k, 320k and 640k Gaussians: 280, 621, 1,684, 5,404, 19,632 and 75,956 ms with 2.91, 3.03, 3.88, 6.71, 12.38 and 23.71 GB; gsplat 0.76 to 2.56 ms and 0.007 to 0.082 GB. Times vary by a few percent between runs |
| `tab:ablations` | `ARM=<arm> paper/ablations/harness.sh`, then `python -m paper.eval.ckpt_eval --checkpoint checkpoints/paper/<arm>/main/step_33000.pt --train_objects paper/splits/n1000.json --out <arm>.jsonl [--control full.jsonl]` | held-out PSNR, difference from `full` (95% interval), LPIPS, training-object PSNR: `full` 34.42, -, 0.0224, 35.69. `no_footprint` 32.71, -1.71 (-1.78 to -1.64), 0.0316, 34.43. `no_rope2d` 29.22, -5.20 (-5.38 to -5.02), 0.0467, 30.50. `patch8` 31.37, -3.05 (-3.15 to -2.95), 0.0379, 32.49. `windowed` 34.62, +0.20 (+0.18 to +0.22), 0.0218, 35.85. `no_eps2d` 34.34, -0.08 (-0.09 to -0.06), 0.0225, 35.63. `values` 35.10, +0.68 (+0.65 to +0.71), 0.0197, 36.29. `seed1` 34.44, +0.02 (0.00 to +0.04), 0.0223, 35.68 |
| Keys and values at other input sizes (section `sec:exp_ablations`) | `python -m paper.eval.input_size --out input_size.jsonl full=<full checkpoint> values=<values checkpoint>` | loss from 20k to 40k Gaussians: `full` -0.80, `values` -1.07, difference -0.28 (95% interval -0.37 to -0.18); to 10k: -1.64 and -1.73 |
| Windowed cross-attention, time and memory (`tab:negative`) | `paper/ablations/step_time.sh` on one L40S, after the `pre` and `no_footprint` harness runs | per step 1.03 s windowed against 1.12 s dense, peak memory 25.3 against 20.1 GB |
| `tab:fullscale`, before the footprint | `ARM=pre DATA=data/train STEPS=104000 DECAY=10000 OUT=checkpoints/paper/scale_pre paper/ablations/harness.sh`, the same with `ARM=pre_no_rope2d` (`OUT=.../scale_pre_no_rope2d`), then `python -m paper.eval.metrics --model <OUT>/main/step_104000.pt --objects data/splits/heldout300.json` | 4 views: with both 34.73 (LPIPS 0.022), without the 2D embedding 30.40 (0.039), with 8 x 8 patches 32.31 (0.033) |
| `fig:nscaling` | `ARM=n1 paper/ablations/harness.sh` (and `n10`, `n100`, `pre` for N = 1,000, `all`), then `ckpt_eval` with `--train_objects paper/splits/n1.json` (`n10.json`, `n100.json`, `n1000.json`, none for `all`) | training objects / held-out / gsplat on the training objects: N = 1 53.36 / 20.81 / 46.31, 10 46.21 / 26.54 / 44.44, 100 38.16 / 30.51 / 44.98, 1,000 34.55 / 32.82 / 45.22, 26,820 33.39 / 33.46 / 45.01. The triangles are the final model's 4-view numbers of `tab:main` |
| `tab:milestones`, `fig:training_curve` | stage 4 of `scripts/train.sh`. A milestone at step N is the decay branch `--resume_from <step_N.pt of the stable run> --steps N+10000 --decay_steps 10000` with a new `--save_dir`, evaluated with `paper.eval.metrics --objects paper/splits/fresh300.json`. The curve: `python -m paper.eval.training_curve <the run's logs> --out figures/data/v22_val.dat` | fresh, 28 views, after 94k, 188k, 282k and 375k steps: 36.20, 37.12, 37.65 and 38.08 |
| `tab:stage_ablation` | `ARM=<arm> paper/ablations/stages.sh` for `two_stage`, `joint`, `scratch` and `scratch_lr`, then `python -m paper.eval.stage_eval two_stage=<...>/step_45000.pt joint=<...>/step_50000.pt scratch=<...> scratch_lr=<...>` | PSNR and LPIPS at 256 px: two_stage 29.98 and 0.0783, joint 26.85 and 0.1257, scratch and scratch_lr 13.12 and 0.5733; validation loss 0.00100, 0.00148, 0.01357, 0.01357 |
| The from-scratch collapse (section `sec:exp_ablations`) | `python -m paper.ablations.scratch_check --init checkpoints/paper/stages/scratch_init.pt scratch=<...> scratch_lr=<...> two_stage=<...>` | both scratch arms output -0.0039 at every pixel for any input |
| Reachable target (section `sec:exp_gap`, appendix `sec:appendix_supporting`) | `ARM=raster_target paper/ablations/harness.sh`, then `ckpt_eval` with `--train_objects paper/splits/n1000.json` | against gsplat on its own input: 33.24 on the held-out objects (`pre`: 33.05) |
| `tab:generalization` | `python -m paper.eval.generalize --out generalize.jsonl` | Ours / gsplat. Training setup 38.74 / 45.24. Pruned again to 5k 31.63 / 36.17, 10k 35.60 / 40.06, 20k 38.75 / 45.28, 40k 35.67 / 50.13 (random pruning: last digits vary). Distance 0.9 37.17 / 40.28, 1.15 38.88 / 42.63, 2.45 37.63 / 43.69, 3.2 24.09 / 41.47. 256 px 33.39 / 41.03, 1,024 px 32.72 / 41.18. Field of view at the same object size 35° 37.60, 40° 38.25, 50° 38.55, 55° 38.14, 60° 37.56 (gsplat 45.10 to 45.20). With `--model shahafvl/gaussianformer-v21`: 45° 37.31, 35° 34.90, 60° 34.14 |
| Edges and `tab:frequency` | `python -m paper.eval.gap_frequency --out gap_frequency.jsonl --crops gap_crops/` | edges (top 10% Sobel): Ours 30.04 and 45.19 on the rest, 71% of its squared error on edges (gsplat 36.20, 53.29, 78%) |
| `tab:frequency`, coherence and the tile-shift test | `python -m paper.eval.gap_shift --crops gap_crops/ --out gap_shift.jsonl` | see the appendix table |
| `tab:overlap` | `python -m paper.eval.gap_overlap --rows gap_frequency.jsonl --crops gap_crops/ --out gap_overlap.jsonl` | see the appendix table |
| Frozen encoder (appendix `sec:appendix_supporting`) | `python -m paper.eval.decoder_fit --mode decoder --object 604 --out decoder.jsonl`, and `--mode full` | after 10,000 steps 45.7 (decoder only) and 46.4 (whole model), gsplat on the input 41.8, 34.5 before the fine-tune. Two runs of this short fine-tune never train exactly alike, and their checkpoints can differ by up to about 1 dB: a rerun gave 44.8 and 46.6 at 10,000 steps, 46.3 and 47.0 at 9,000 |
| `tab:camera_path`, `fig:filmstrip` | `python -m paper.eval.camera_path --out camera_path/`, `python -m paper.eval.filmstrip --object 23 --out figures/camera_path/` | per frame 38.52 (gsplat 44.12), worst frame per object 35.70, spread over frames 1.38, frame to frame 42.98 (gsplat 47.74) |
| `fig:ablation_renders` | `python -m paper.eval.ablation_tiles --out figures/ablations final=shahafvl/gaussianformer-v22 full_no_footprint=shahafvl/gaussianformer-v21 harness_all=<full> harness_no_footprint=<no_footprint> harness_no_rope2d=<no_rope2d> harness_patch8=<patch8> full94k=<scale_pre> full94k_no_rope2d=<scale_pre_no_rope2d>` | object 1149, view 0: 34.48, 32.03, 30.79, 27.24, 25.77, 27.06, 29.48 and 26.18 |
| `tab:real_captures`, `fig:real_scene`, `fig:real_all` | `python -m paper.real.real_scene --ply data/mipnerf360/bonsai_splat/splat.ply --out real/bonsai --half 2.0 --upper --figure_views 1,4`, the same for counter and kitchen, and for garden with `--center=0,-0.5,0`; then `python -m paper.real.real_tiles --keep 20000 --out figures/real bonsai=real/bonsai counter=real/counter garden=real/garden kitchen=real/kitchen` | Ours / gsplat over the whole frame at 20k, 80k and 160k: bonsai 34.19 / 35.77, 33.81 / 43.58, 31.09 / 48.77; counter 31.80 / 34.45, 29.98 / 37.99, 28.37 / 40.84; garden 30.50 / 32.45, 29.62 / 37.50, 27.31 / 40.21; kitchen 32.02 / 36.72, 28.65 / 41.62, 25.81 / 44.54 (random pruning and splat training: a few hundredths to tenths of a dB). On the crop at 20k, gsplat leads by 1.6 to 4.7 dB |
| `tab:per_object`, `fig:tomatoes`, `fig:slipper` | none | per-object training is described in the appendix and is not part of this package |

## Training the models

`scripts/train.sh` runs the four stages of the final model (about 1,300 GPU-hours), and
`BASE=shahafvl/gaussianformer-256px scripts/train.sh` starts from the published end of stage 2 and runs stages 3 and
4 only (about 620 GPU-hours).

- **Harness** (`paper/ablations/harness.sh`). From `shahafvl/gaussianformer-256px`: 3,000 steps at 256 px with the
  arm's `--model_cfg` (warmup of 101 steps, cosine decay over the last 1,000, log-L1 only, a checkpoint every 1,000
  steps), then 33,000 steps at 512 px (warmup of 1,000 steps, decay over the last 3,000, 0.5 log-L1 + 0.5 LPIPS-VGG, a
  checkpoint every 2,000 steps). Both stages use a learning rate of 5e-5, a background weight of 0.05 and 8 GPUs with
  one view each, on the objects of `paper/splits/n1000.json`. The N-sweep lists `n1.json`, `n10.json` and `n100.json`
  are repeated round-robin to 1,000 entries, so every arm has about the same epoch length. Validation uses the 100
  objects of `data/splits/val100.json` at distance 1.7.
- **Stages** (`paper/ablations/stages.sh`). 256 px on all 26,820 training objects with only their 14 views at distance
  1.7, log-L1 without background weighting, as in the first two stages. The random initialization comes from
  `paper/ablations/scratch_init.py`.
- **Raster targets** (`paper/data/raster_targets.py`). gsplat renders of each harness object's pruned input at its 28
  training cameras replace the full-splat renders as the training targets.

## Differences from the runs in the paper

The paper's training runs used a development trainer that `training/train.py` replaces with the same settings
(learning rate and schedule, AdamW with weight decay 0.01, gradient clipping at 1.0, the loss and its weights, bf16
autocast, one random rotation per sample, one random view of every object per epoch, batch 8 on 8 GPUs, the same
objects and views). The development code and this package render exactly the same images from the same
weights. These differences remain:

- **Data.** The paper used the data of the development pipeline. `data/prepare.py` reproduces its full splats bit for
  bit and its renders to within 1/255. The pruned inputs depend on the random views of the fine-tune, so regenerated
  inputs differ slightly from the paper's.
- **First stages of the final model.** Its first stage was trained on 13,405 objects instead of 26,820, and its first
  two stages saw only the 14 views at distance 1.7, not all 28. The published end of stage 2,
  `shahafvl/gaussianformer-256px`, is that model, so starting from it reproduces stages 3 and 4.
- **Resuming.** The paper's runs were preempted and resumed several times; the development trainer resumed at the
  start of the next epoch, while `training/train.py` repeats the interrupted one. Without `--seed`, neither seeds its
  random rotations, so no two runs see the same samples.
- **Checkpoint names.** The development trainer wrote `full_step_N.pt`, `training/train.py` writes `step_N.pt`.
