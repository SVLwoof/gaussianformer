# Reproducing the paper

Every table and figure of the GaussianFormer paper comes from a command below. Run the commands from the repository
root in its environment: `uv sync`, then prefix each command with `uv run` or activate `.venv`. The evaluation scripts
use the released model `shahafvl/gaussianformer` unless `--model` names another Hugging Face id or a `.pt` checkpoint
of `training/train.py`, and `--limit N` runs them on the first N objects only.

The expected numbers are the paper's. Times and memory were measured on one NVIDIA L40S with torch 2.9.1 and gsplat
1.5.3. On an L40S the evaluation scripts give the paper's per-view numbers and figure tiles exactly. The model's bf16
output changes slightly with the GPU type: on an NVIDIA A40, single views differ by up to 0.06 dB and means over a few
objects by less than 0.01 dB, while gsplat renders do not change. Three
steps draw random numbers: the fine-tune of a splat pruned again (`gaussianformer.splat.prune`), the training of the
real-capture splats, and the training runs. Numbers that depend on them vary in the last digits, and a retrained
real-capture splat has a slightly different number of Gaussians in each region.

## Setup

```bash
scripts/prepare_data.sh                         # data/train, data/val: inputs and ground truth
python -m paper.data.full_splats                # data/val/full_h5s: the full splats of the 300 held-out objects
for scene in bonsai counter garden kitchen; do  # real captures from Mip-NeRF 360 (images CC BY 4.0)
  python -m paper.real.fetch_mipnerf360 --scene $scene --out data/mipnerf360
  python -m paper.real.train_3dgs --scene data/mipnerf360/$scene --out data/mipnerf360/${scene}_splat
done
```

The full splats are needed by the scripts that render new cameras (cost, generalization, camera path, teaser).
`fetch_mipnerf360.py` downloads only the COLMAP model and the 4x downsampled images of a scene out of the 12.5 GB
archive. `train_3dgs.py` trains a splat with gsplat, the standard 3DGS recipe and view-independent color, in 5 to 15
minutes per scene on one GPU.

The training runs use `training/train.py` on 8 GPUs and build their training directories (symbolic links into
`data/train` and `data/val`) under `data/ablations/`:

```bash
ARM=full paper/ablations/harness.sh        # ARM = full, no_rope2d, patch8, dense, raster_target, n1, n10, n100, all
ARM=two_stage paper/ablations/stages.sh    # ARM = two_stage, joint, scratch, scratch_lr
```

## Paper items

The first column names the item by its LaTeX label. "Model" is GaussianFormer, "gsplat" is gsplat on the same pruned
20k-Gaussian input, and "unpruned" is the ground truth, gsplat of the full splat. Numbers are PSNR in dB, followed by
SSIM and LPIPS where the paper gives them.

| Paper item | Command | Expected |
|---|---|---|
| `tab:main`, held-out rows | `python -m paper.eval.metrics --out heldout300.jsonl` | gsplat vs unpruned 44.97 / 0.9959 / 0.0042, model vs unpruned 37.08 / 0.9782 / 0.0135, model vs gsplat 37.43 / 0.9798 / 0.0129. The model beats gsplat on 0 of 1,200 views and is closer to the unpruned render on 3.7% of the pixels |
| `tab:main`, training-object rows | `python -m paper.eval.metrics --data data/train --objects data/splits/train300.json --out train300.jsonl` | model vs unpruned 37.19 / 0.9798 / 0.0128, model vs gsplat 37.53 / 0.9812 / 0.0124, gsplat vs unpruned 45.01 / 0.9961 / 0.0041. The model beats gsplat on 1 of 1,200 views and is closer on 3.9% of the pixels |
| `tab:cost` and the time per stage | `python -m paper.eval.cost` | 194.87M parameters (scene encoder 113.28M, view decoder 81.56M). For 1, 4 and 14 views per call: model 255.7, 625.5 and 1,812.6 ms, peak memory 2.82, 7.69 and 13.01 GB, gsplat 0.59, 0.76 and 1.13 ms (0.89, 1.01 and 1.76 ms on the full splat). Scene encoder 154.5 ms, view decoder 104.2 ms for one view and 1,661.1 ms for 14 |
| `tab:scaling` | `python -m paper.eval.memory_scaling --ply data/mipnerf360/garden_splat/splat.ply` | for 20k, 40k, 80k, 160k, 320k and 640k Gaussians: model 261.5, 568.6, 1,532, 4,997, 18,572 and 73,636 ms with 2.91, 3.03, 3.88, 6.71, 12.38 and 23.71 GB, gsplat 0.85, 0.90, 1.25, 1.58, 1.93 and 2.54 ms with 0.007, 0.009, 0.014, 0.030, 0.044 and 0.082 GB |
| `tab:generalization` | `python -m paper.eval.generalize --out generalize.jsonl` | model / gsplat. Input of 5k Gaussians 32.94 / 36.20, 10k 35.78 / 40.09, 20k 37.50 / 45.26, 40k 37.35 / 50.14, the stored 20k input 37.52 / 45.24. Distance 0.9: 35.99 / 40.28, 1.15: 37.43 / 42.63, 2.45: 36.92 / 43.69, 3.2: 23.77 / 41.47. 256 px 29.07 / 41.03, 1024 px 29.89 / 41.18. Field of view at the same object size, 35°: 35.11 / 45.18, 40°: 36.45 / 45.20, 50°: 37.16 / 45.20, 55°: 36.06 / 45.13, 60°: 34.60 / 45.10. At distance 1.7, 35°: 35.11 / 43.83, 55°: 35.86 / 44.70 |
| `tab:camera_path` | `python -m paper.eval.camera_path --out camera_path/` | per frame 37.47 (gsplat 44.12), worst frame per object 34.84, spread over frames 1.34, frame to frame 42.10 (gsplat 47.74) |
| `fig:filmstrip` | `python -m paper.eval.filmstrip --object 23 --out figures/camera_path/` | frames 0, 12, ..., 84 of object 23 |
| `tab:real_captures` | `python -m paper.real.real_scene --ply data/mipnerf360/bonsai_splat/splat.ply --out real/bonsai --half 2.0 --upper`, the same for counter and kitchen, and for garden with `--center 0,-0.5,0` | splats: bonsai 2,002,764 Gaussians and 31.04 dB on the held-out photos, counter 1,808,451 and 28.11, garden 7,807,457 and 26.84, kitchen 2,381,714 and 30.63. Model / gsplat at 20k, 80k and 160k: bonsai (region of 346,027) 31.75 / 35.60, 33.48 / 43.58, 32.19 / 48.83. Counter (732,862) 28.31 / 34.49, 29.04 / 37.92, 29.01 / 40.72. Garden (994,061) 27.86 / 32.68, 29.02 / 37.33, 28.74 / 40.54. Kitchen (1,284,974) 27.14 / 36.55, 27.69 / 41.58, 27.45 / 44.43 |
| `fig:real_scene` | the bonsai command above with `--figure_views 1,4` | tiles `v01_*.png` and `v04_*.png`. At 80k the model scores 33.48 / 0.955 / 0.032 and gsplat 43.58 / 0.995 / 0.004 |
| Edges (section `sec:exp_gap`) and `tab:frequency` | `python -m paper.eval.gap_frequency --out gap_frequency.jsonl --crops gap_crops/` | on the top 10% edge pixels the model scores 28.70 and 44.21 on the rest, gsplat 36.20 and 53.29. Edges hold 72% of the model's squared error (gsplat 78%). Bands from the lowest to above 1/4 cycles per pixel: share of the error, model .050 .047 .085 .152 .272 .394, gsplat .015 .022 .049 .113 .255 .546. Power vs the reference, model .995 1.000 .997 .989 .967 .882, gsplat 1.001 1.000 .999 .996 .980 .908. Error of the model over gsplat 24.7 15.7 11.6 8.4 6.3 4.5 |
| `tab:frequency`, coherence, and the tile-shift test | `python -m paper.eval.gap_shift --crops gap_crops/ --out gap_shift.jsonl` | coherence, model 1.000 .998 .995 .988 .966 .886, gsplat 1.000 1.000 1.000 .999 .995 .974. Shifting each 16 px tile by up to 2 px: model 31.45 to 31.72 dB (5.9% of the error removed), gsplat 39.91 to 39.94 (0.7%) |
| `tab:overlap` | `python -m paper.eval.gap_overlap --rows gap_frequency.jsonl --crops gap_crops/ --out gap_overlap.jsonl` | 128.2 Gaussians per object pixel on average, median 130. For 1, 2-3, 4-7, ..., 256 or more: share of pixels 7.5, 5.6, 4.3, 3.1, 2.8, 5.0, 22.5, 41.9 and 7.4%, model 50.18, 43.82, 33.89, 30.30, 27.92, 27.43, 30.34, 31.96 and 33.60, gsplat 57.36, 49.42, 43.25, 37.38, 33.84, 34.94, 38.53, 40.65 and 42.97 |
| `fig:qualitative` | `python -m paper.eval.tiles --objects 604,95,820 --out figures/qualitative/` | the objects at the 10th, 50th and 90th percentile (`--rows heldout300.jsonl --percentiles 10,50,90` picks them), view 0: model 31.68, 39.57 and 40.95, gsplat 41.57, 43.61 and 46.55 |
| `fig:failures` | `python -m paper.eval.tiles --rows heldout300.jsonl --worst 4 --out figures/failures/` | objects 395, 1276, 935 and 1204, each at its worst view: model 21.37, 25.30, 28.37 and 28.53, gsplat 48.55, 35.97, 39.56 and 42.37 |
| `fig:teaser` | `python -m paper.eval.teaser --out figures/teaser/` | object (view) 99 (0) 39.16, 244 (0) 37.55, 1545 (0) 38.08, 1392 (5) 37.77, 1022 (0) 36.50, 631 (5) 38.38. The 50 candidates and these six were picked by eye |
| `fig:histogram` | `python -m paper.eval.histogram --rows heldout300.jsonl --out figures/data/heldout_hist.dat` | model 23.5 to 43.7 dB with a median of 37.5, gsplat 38.3 to 52.3 |
| `tab:ablations` | `ARM=<arm> paper/ablations/harness.sh`, then `python -m paper.eval.ckpt_eval --checkpoint checkpoints/paper/<arm>/main/step_33000.pt --train_objects paper/splits/n1000.json` | held-out PSNR and LPIPS, then training-object PSNR. `full` 32.82, 0.0310, 34.55. `no_rope2d` 28.72, 0.0512, 30.13. `patch8` 30.54, 0.0451, 31.95. `dense` 32.71, 0.0316, 34.43 |
| `tab:ablations`, time per step and memory | `paper/ablations/step_time.sh` on one GPU, after the harness runs | the time per step is still a placeholder in the paper. Peak memory on one L40S: `full` 31.8 GB, `dense` 20.1 GB, `patch8` 22.0 GB |
| Full-scale run without the 2-D RoPE (section `sec:exp_ablations`) | `ARM=no_rope2d DATA=data/train STEPS=104000 DECAY=10000 OUT=checkpoints/paper/scale_no_rope2d paper/ablations/harness.sh`, the control with `ARM=full` and `OUT=checkpoints/paper/scale_full`, then `python -m paper.eval.metrics --model <OUT>/main/step_104000.pt` | without it 30.40 / 0.9413 / 0.0390, control 34.73 / 0.9678 / 0.0218 (model vs gsplat 30.60 and 35.02) |
| N-sweep (a planned figure of section `sec:exp_scaling`) | `ARM=n1 paper/ablations/harness.sh` (or `n10`, `n100`, `full` for N = 1,000, `all`), then `ckpt_eval` as above with `--train_objects paper/splits/n1.json` (`n10.json`, `n100.json`, `n1000.json`, none for `all`) | training objects / held-out: N = 1 53.36 / 20.81 (gsplat on its object 46.31), N = 100 38.16 / 30.51, N = 1,000 34.55 / 32.82. N = 10 and N = 26,820 are not measured in the paper yet |
| Raster-target arm (planned, section `sec:exp_gap`) | `ARM=raster_target paper/ablations/harness.sh`, then `ckpt_eval` with `--train_objects paper/splits/n1000.json` | not measured in the paper yet |
| `tab:stage_ablation` | `ARM=<arm> paper/ablations/stages.sh` for each of `two_stage`, `joint`, `scratch` and `scratch_lr`, then `python -m paper.eval.stage_eval two_stage=checkpoints/paper/stages/two_stage/step_45000.pt joint=checkpoints/paper/stages/joint/step_50000.pt scratch=checkpoints/paper/stages/scratch/step_50000.pt scratch_lr=checkpoints/paper/stages/scratch_lr/step_50000.pt` | PSNR and LPIPS at 256 px: two_stage 29.98 and 0.0783, joint 26.85 and 0.1257, scratch and scratch_lr 13.12 and 0.5733. The validation loss is the last `validation loss` line of each run's log: 0.00100, 0.00148, 0.01357 and 0.01357 |
| The from-scratch collapse (section `sec:exp_ablations`) | `python -m paper.ablations.scratch_check --init checkpoints/paper/stages/scratch_init.pt scratch=<...> scratch_lr=<...> two_stage=<...>` with the checkpoints above | both scratch arms output -0.0039 at every pixel for any input. Their weights moved by 4.1% and 14.4% of their norm, and every weight matrix by at least 2.2% and 8.9% |
| `fig:training_curve` and `tab:milestones` | stage 4 of `scripts/train.sh`. A milestone at step N is the decay branch `--resume_from <step_N.pt of the stable run> --steps N+10000 --decay_steps 10000` with a new `--save_dir`, evaluated with `paper.eval.metrics --model` | held-out PSNR after 94k, 188k, 282k and 375k steps: 34.73, 35.79, 36.56 and 37.08. The released run's intermediate checkpoints and logs are not published |
| `tab:per_object`, `fig:tomatoes`, `fig:slipper` | none | per-object (codec) training is described in the appendix and is not part of this package |

The training cost of the released model (Appendix `sec:appendix_reproducibility`) comes from its run logs.
`scripts/train.sh` runs its four stages, and `BASE=shahafvl/gaussianformer-256px scripts/train.sh` runs stages 3 and
4 only (about 940 of the 1,645 GPU-hours).

## Recipes of the training runs

- **Harness** (`paper/ablations/harness.sh`). It starts from the published stage-2 checkpoint
  `shahafvl/gaussianformer-256px`. Then 3,000 steps at 256 px with the arm's `--model_cfg`: warmup of 101 steps,
  cosine decay over the last 1,000, log-L1 only, a checkpoint every 1,000 steps. Then 33,000 steps at 512 px: warmup
  of 1,000 steps, decay over the last 3,000, 0.5 log-L1 + 0.5 LPIPS (VGG), a checkpoint every 2,000 steps. Both
  stages use a learning rate of 5e-5, a background weight of 0.05 and 8 GPUs with one view each. The training
  objects are `paper/splits/n1000.json`. The N-sweep lists `n1.json`, `n10.json` and `n100.json` are repeated
  round-robin to 1,000 entries (`scene_50000`, `scene_50001`, ...), so every arm has about the same epoch length.
  Validation uses the 100 objects of `data/splits/val100.json` at distance 1.7 (14 views each).
- **Stages** (`paper/ablations/stages.sh`). 256 px on all 26,820 training objects with only their 14 views at
  distance 1.7, log-L1 without background weighting, as in the first two stages of the released model. The random
  initialization comes from `paper/ablations/scratch_init.py`: the default `GaussianFormerConfig` with PyTorch's
  default initialization after `torch.manual_seed(0)` on the CPU, which gives the paper's initialization bit for bit.
- **Raster targets** (`paper/data/raster_targets.py`). gsplat renders of each harness object's pruned input at its
  28 training cameras replace the full-splat renders as the training targets.

## Differences from the runs in the paper

The paper's harness, N-sweep and full-scale runs used the development trainer, which `training/train.py` replaces
with the same settings: learning rate and schedule (warmup, constant, cosine decay to 1%), AdamW with weight decay
0.01, gradient clipping at 1.0, the loss, its weights, the background weight and its threshold, bf16 autocast, one
random rotation per sample, one random view of every object per epoch, batch 8 on 8 GPUs, the checkpoint cadence
with the last 2 checkpoints kept, and the same training and validation objects and views. The stage ablation already
used `training/train.py`. These differences remain:

- **Starting checkpoint.** The paper's runs started from the development copy of the stage-2 checkpoint. Its
  published copy `shahafvl/gaussianformer-256px` has the same weights, bit for bit.
- **Data.** The paper used the data of the development pipeline. `data/prepare.py` and `paper/data/full_splats.py`
  reproduce its full splats bit for bit and its renders to within 1/255. The pruned inputs depend on the random views
  of the fine-tune, so regenerated inputs differ slightly from the paper's.
- **Resuming.** The paper's runs were preempted and resumed several times. The development trainer resumed at the
  start of the next epoch, while `training/train.py` repeats the interrupted one, so the order of the samples
  differs after a resume. Neither trainer seeds its random rotations, so no two runs see the same samples.
- **Checkpoint names.** The development trainer wrote `full_step_N.pt`, `training/train.py` writes `step_N.pt`.
- **Hardware.** The paper's training runs ran on NVIDIA L40S and RTX Pro 6000 GPUs.
