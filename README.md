<h1 align="center">Pantin: Predicting 3D Articulations From Continuous Representations</h1>

<p align="center">
  <strong>Louis Martinez</strong> &nbsp;·&nbsp; <strong>Maks Ovsjanikov</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.27679"><img src="https://img.shields.io/badge/arXiv-2612.27679-b31b1b?style=flat&logo=arxiv&logoColor=white&labelColor=1f2937" alt="arXiv:2612.27679"></a>
  <a href="https://lmartinez2001.github.io/pantin"><img src="https://img.shields.io/badge/Project-Website-2563eb?style=flat&logo=githubpages&logoColor=white&labelColor=1f2937" alt="Project Website"></a>
  <a href="https://huggingface.co/LouisM2001/pantin"><img src="https://img.shields.io/badge/Checkpoints-Hugging_Face-0f766e?style=flat&logo=huggingface&logoColor=white&labelColor=1f2937" alt="Pantin Checkpoints"></a>
  <a href="https://huggingface.co/datasets/LouisM2001/pantin-lightwheel"><img src="https://img.shields.io/badge/Lightwheel-Dataset-0f766e?style=flat&logo=huggingface&logoColor=white&labelColor=1f2937" alt="Lightwheel Preprocessed Dataset"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10+-3776ab?style=flat&logo=python&logoColor=white&labelColor=1f2937" alt="Python 3.10+"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/PyTorch-2.4+-ee4c2c?style=flat&logo=pytorch&logoColor=white&labelColor=1f2937" alt="PyTorch 2.4+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat&labelColor=1f2937" alt="MIT License"></a>
</p>

## Overview

Pantin recovers rigid articulated parts, kinematic trees, joint axes, and joint motion limits from a single static 3D point cloud using geometry alone. A triplane encoder initialized from [PartField](https://github.com/nv-tlabs/PartField) learns motion-aware continuous point features by seeing pairs of poses during training through a hierarchical contrastive objective and per-point screw supervision. At test time, a single static cloud is encoded once: parts are recovered by clustering the feature field (optionally refined on mesh components), joints are fit from the predicted twist field, and motion limits are extracted as zero crossings of a learned latent barrier function along a neural articulation flow.

<p align="center">
  <img src="static/pipeline.png" alt="Pantin two-stage pipeline overview">
</p>

### Repository Layout

```text
configs/            # Hydra training, model, loss, transport, and dataset configs
src/
  joints.py         # Shared joint codes, URDF vocabularies, and readout constants
  screw.py          # SE(3) screw / twist algebra and least-squares axis fitting
  config/           # Hydra composition and boundary configuration validation
  data/             # Forward kinematics, URDF/precomputed asset IO, loaders, augmentations
  model/            # PVCNN + TriplaneTransformer, FlowTransport, checkpoint & encoding API
  losses/           # Hierarchical InfoNCE, cross-pose InfoNCE, pose code, twist, barrier SDF
  inference/        # Clustering, mesh/spatial refinement, joint readout, kinematic tree, bounds
  eval/             # Parallel benchmark runner, metrics (rest, articulated, Table 3, limits)
scripts/py/
  download_lightwheel.py # Download & unpack preprocessed Lightwheel benchmark from Hugging Face
  evaluate.py       # Parallel multi-GPU benchmark evaluation and summary CLI
  precompute_dataset.py  # Offline URDF -> precomputed asset converter
train.py            # Hydra training entry point (Stage 1 encoder & Stage 2 range module)
infer.py            # Single-cloud (.ply/.npy/.npz) and dataset-split inference CLI
tests/              # Unit and contract test suite
```

## Installation

Pantin uses [`uv`](https://docs.astral.sh/uv/) on Python 3.10+:

```bash
git clone --recursive https://github.com/lmartinez2001/pantin.git
cd pantin

# Create .venv and install locked dependencies + editable package
uv sync --frozen
```

Run the test suite:

```bash
uv run pytest tests -q
```

> [!NOTE]
> The optional `thirdp/particulate` submodule is only required when computing Particulate's Table-3 box-sampling metrics during evaluation (`git submodule update --init`). Training and `infer.py` run without it.

## Pretrained Checkpoints

Pretrained checkpoints are hosted on Hugging Face at [`LouisM2001/pantin`](https://huggingface.co/LouisM2001/pantin):

| Checkpoint | Stage | Training recipe | Description |
|---|---|---|---|
| `pantin_stage1_encoder.ckpt` | Stage 1 | 400-epoch encoder + 50-epoch cosine tail (`pa8_long_tail50`) | Triplane trunk, normals branch, and twist head (parts, kinematic tree, joint axes) |
| `pantin_stage2_full.ckpt` | Stage 2 | 30-epoch range fine-tune on last transformer block (`rs30b1_tail408`) | Full model reported in the paper (Stage 1 + latent flow + barrier limit head) |

Download checkpoints into `checkpoints/`:

```bash
uv run hf download LouisM2001/pantin \
  --include "checkpoints/*" \
  --local-dir .
```

## Quickstart Inference

Run Pantin on any standalone point cloud (`.ply`, `.npy` of shape `(N, 3)` or `(N, 6)`, or `.npz` with `pc` and optional `normals`):

```bash
uv run infer.py \
  --ckpt checkpoints/pantin_stage2_full.ckpt \
  --input path/to/object.ply \
  --num-clusters 4 \
  --output-dir predictions
```

For K-free inference without specifying `--num-clusters`, select a K-free clusterer such as `--clustering-method kmotion`:

```bash
uv run infer.py \
  --ckpt checkpoints/pantin_stage2_full.ckpt \
  --input path/to/object.ply \
  --num-clusters 16 \
  --clustering-method kmotion \
  --output-dir predictions
```

To run inference on a benchmark dataset split (saving one compressed `.npz` per object with `point_labels`, `part_screws`, `tree_edges`, `theta_lower`, `theta_upper`, and world-frame articulated bounds):

```bash
uv run infer.py \
  --ckpt checkpoints/pantin_stage2_full.ckpt \
  --split val \
  --index 0 \
  --output-dir predictions \
  dataset=partnet_test
```

## Datasets & Preprocessing

Place datasets under `datasets/` matching the layout expected by `src/data/loaders/corpora.py`:

| Corpus | Default path | Role |
|---|---|---|
| PartNet-Mobility | `datasets/partnet-mobility/` | Training + `partnet_test` (77 objects) |
| GRScenes | `datasets/grscenes/` | Training |
| Articraft | `datasets/articraft/data/` | Training (filtered split: `particulate_articraft_clean`) |
| Lightwheel | `datasets/lightwheel/` | Evaluation only (243 objects, [preprocessed on HF](https://huggingface.co/datasets/LouisM2001/pantin-lightwheel), CC-BY-NC-4.0) |
| ACD | `datasets/acd/` | Evaluation only (`acd_test`, 135 objects) |

### Lightwheel Benchmark (Preprocessed)

The preprocessed Lightwheel evaluation benchmark (all 243 assets converted to URDF and packed with precomputed rest-pose geometry) is hosted on Hugging Face at [`LouisM2001/pantin-lightwheel`](https://huggingface.co/datasets/LouisM2001/pantin-lightwheel) under the upstream **CC-BY-NC-4.0** license (non-commercial research use, evaluation only — never train on it). Download and unpack it directly into `datasets/lightwheel/` with:

```bash
uv run scripts/py/download_lightwheel.py
```

The unpacked directory already includes `<uid>.meta.json` and `<uid>.geom.npz` alongside `model.urdf` and `assets/meshes/*.ply`, so no additional `precompute_dataset.py` pass is needed before running `evaluate.py` or `infer.py dataset=lightwheel`.

### Precomputing Other Corpora

For fast multi-worker training on PartNet-Mobility, GRScenes, Articraft, or ACD, precompute URDF meshes and kinematics once per corpus:

```bash
# Precompute every split of a training group
uv run scripts/py/precompute_dataset.py --group particulate_articraft_clean

# Or precompute one corpus at a time (partnet, grscenes, articraft, lightwheel, acd, ...)
uv run scripts/py/precompute_dataset.py --dataset partnet
```

## Training

Training uses PyTorch Lightning with Hydra overrides. Set `WANDB_PROJECT=<project>` to log to Weights & Biases; if unset (or `WANDB_MODE=disabled`), metrics are logged locally via Lightning's `CSVLogger`.

### Stage 1: Encoder Trunk & Twist Head

Download PartField's pretrained `model_objaverse.ckpt` from [`mikaelaangel/partfield-ckpt`](https://huggingface.co/mikaelaangel/partfield-ckpt) (or pass `partfield_init=/path/to/model_objaverse.ckpt`), then train on `particulate_articraft_clean` with `Beta(0.5, 0.5)` pose sampling:

```bash
uv run hf download mikaelaangel/partfield-ckpt model_objaverse.ckpt \
  --local-dir checkpoints/partfield

# Constant-LR trunk training (effective batch 8 across 2 GPUs)
uv run train.py -c configs/config.yaml \
  name=pantin_stage1 \
  partfield_init=checkpoints/partfield/model_objaverse.ckpt \
  dataset=particulate_articraft_clean \
  dataset.train_batch_size=4 \
  dataset.train_pose_dist=beta \
  lr=1e-4 \
  lr_decay_epochs=0 \
  grad_clip_norm=5 \
  training_epochs=360

# 50-epoch cosine decay tail to 0.1x LR
uv run train.py -c configs/config.yaml \
  name=pantin_stage1_tail \
  ckpt_path=exp_results/pantin_stage1/<stamp>/last.ckpt \
  dataset=particulate_articraft_clean \
  dataset.train_batch_size=4 \
  dataset.train_pose_dist=beta \
  lr=1e-4 \
  lr_decay_epochs=50 \
  lr_final_ratio=0.1 \
  grad_clip_norm=5 \
  training_epochs=50
```

### Stage 2: Range Module (Latent Flow & Barrier Head)

Hot-start from the Stage 1 trunk, enable the barrier losses, mix 25% rest poses, and fine-tune only the last transformer block + heads:

```bash
uv run train.py -c configs/config.yaml \
  name=pantin_stage2 \
  ckpt_path=checkpoints/pantin_stage1_encoder.ckpt \
  dataset=particulate_articraft_clean \
  dataset.train_pose_dist=beta \
  dataset.train_rest_prob=0.25 \
  dataset.sample_pair=false \
  dataset.pair_correspondence=false \
  loss.use_cross_pose=false \
  loss.use_barrier=true \
  trunk_last_blocks=1 \
  trunk_lr=2e-5 \
  lr=1e-4 \
  lr_decay_epochs=30 \
  grad_clip_norm=5 \
  training_epochs=30
```

## Evaluation

Evaluate a full Stage 2 checkpoint on `partnet_test`, `lightwheel`, and `acd_test` with predicted barrier limits (`--art-ranges barrier`) and the default refinement stack (`kmeans+mesh+absorb+spatial+body`):

```bash
# Rest-pose segmentation, joints, articulated gIoU (predicted limits), and GT-part limits
uv run scripts/py/evaluate.py \
  --model checkpoints/pantin_stage2_full.ckpt \
  --datasets partnet_test,lightwheel,acd_test \
  --methods kmeans \
  --art-ranges barrier \
  --gpus 0,1 \
  --workers-per-gpu 4 \
  --out results/eval_pantin.jsonl

# Random-pose joint-limit evaluation
uv run scripts/py/evaluate.py \
  --model checkpoints/pantin_stage2_full.ckpt \
  --datasets partnet_test_random,lightwheel_random,acd_test_random \
  --methods kmeans \
  --refine none \
  --art-ranges barrier \
  --no-articulated \
  --gpus 0 \
  --out results/eval_pantin_random.jsonl

# Re-summarize an existing JSONL file without a GPU
uv run scripts/py/evaluate.py --summarize results/eval_pantin.jsonl
```

## Citation

If you find Pantin useful in your research, please cite:

```bibtex
@article{Martinez2026Pantin,
  title={Pantin: Predicting 3D Articulations From Continuous Representations},
  author={Louis Martinez and Maks Ovsjanikov},
  journal={arXiv preprint arXiv:2612.27679},
  year={2026},
  url={https://arxiv.org/abs/2612.27679}
}
```
