---
license: mit
library_name: pytorch
tags:
  - 3d
  - point-cloud
  - articulated-objects
  - kinematics
  - computer-vision
---

<h1 align="center">Pantin: Pretrained Checkpoints</h1>

<p align="center">
  <strong>Pantin: Predicting 3D Articulations From Continuous Representations</strong><br>
  Louis Martinez &nbsp;·&nbsp; Maks Ovsjanikov
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.27679"><img src="https://img.shields.io/badge/arXiv-2612.27679-b31b1b?style=flat&logo=arxiv&logoColor=white&labelColor=1f2937" alt="arXiv:2612.27679"></a>
  <a href="https://github.com/lmartinez2001/pantin"><img src="https://img.shields.io/badge/Code-GitHub-181717?style=flat&logo=github&logoColor=white&labelColor=1f2937" alt="GitHub Code"></a>
  <a href="https://lmartinez2001.github.io/pantin"><img src="https://img.shields.io/badge/Project-Website-2563eb?style=flat&logo=githubpages&logoColor=white&labelColor=1f2937" alt="Project Website"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat&labelColor=1f2937" alt="MIT License"></a>
</p>

Official pretrained weights for **Pantin**, recovering rigid articulated parts, kinematic trees, joint axes, and joint motion limits from a single static 3D point cloud.

## Which Checkpoint Should I Use?

- **For inference and paper evaluation**: use **`checkpoints/pantin_stage2_full.ckpt`**. It is self-contained and includes the full pipeline (triplane encoder, twist head, latent articulation flow, and barrier limit head).
- **For Stage 2 retraining or encoder-only ablations**: use **`checkpoints/pantin_stage1_encoder.ckpt`**, the Stage 1 trunk before Stage 2 range fine-tuning.

## Checkpoints

| File | Stage | Tensors | Size | Training summary | Contents |
|---|---|---:|---:|---|---|
| `checkpoints/pantin_stage2_full.ckpt` | Stage 2 (full) | 204 | 388 MB | 30 epochs on last transformer block + range heads (`rs30b1_tail408`) | Complete model: PVCNN + TriplaneTransformer + normals branch + twist head + feature head + `FlowTransport` + barrier head |
| `checkpoints/pantin_stage1_encoder.ckpt` | Stage 1 (encoder) | 188 | 387 MB | 360 epochs constant LR + 50-epoch cosine tail (`pa8_long_tail50`) | Encoder trunk + normals branch + twist head (parts, kinematic tree, joint axes; no barrier head) |

### Checkpoint Format

Each `.ckpt` file is a weights-only PyTorch Lightning checkpoint containing:

- `state_dict`: CPU float32 tensors with top-level module keys (`pvcnn.*`, `triplane_transformer.*`, `normals_mlp.*`, `twist_head.*`, `logit_scale`, plus `feature_head.*`, `transport.*`, `barrier_head.*` in Stage 2).
- `hyper_parameters.cfg`: sanitized model configuration dictionary (no optimizer states or internal paths).
- `epoch`, `global_step`: training step counters.

## Download

Using the Hugging Face CLI from the root of the [Pantin repository](https://github.com/lmartinez2001/pantin):

```bash
# Download the full Stage 2 model (recommended)
uv run hf download LouisM2001/pantin \
  checkpoints/pantin_stage2_full.ckpt \
  --local-dir .

# Or download both checkpoints
uv run hf download LouisM2001/pantin \
  --include "checkpoints/*" \
  --local-dir .
```

## Quickstart

### CLI Inference on a Single Point Cloud

```bash
uv run infer.py \
  --ckpt checkpoints/pantin_stage2_full.ckpt \
  --input path/to/object.ply \
  --num-clusters 4 \
  --output-dir predictions
```

### Loading in Python

```python
import torch
from src.model.inference import encode_sample, load_model

model, cfg = load_model("checkpoints/pantin_stage2_full.ckpt", device="cuda")

# pc: (N, 3) normalized to [-0.9, 0.9], normals: (N, 3) unit vectors
encoded = encode_sample(model, pc, normals)
point_features = encoded["point_features"]  # (N, 416) part-identity features
pose_code = encoded["pose_code"]  # (N, 32)  joint-state channels
twists = encoded["twists"]  # (N, 6)   origin-reduced SE(3) screws
embeddings = encoded["embeddings"]  # (N, 128) barrier-flow latents
```

### Benchmark Evaluation

```bash
uv run scripts/py/evaluate.py \
  --model checkpoints/pantin_stage2_full.ckpt \
  --datasets partnet_test,lightwheel,acd_test \
  --methods kmeans \
  --art-ranges barrier \
  --gpus 0 \
  --out results/eval_pantin.jsonl
```

## Training Data & License

- **Initialization**: Stage 1 initializes the PVCNN and triplane transformer from [PartField](https://github.com/nv-tlabs/PartField) (`model_objaverse.ckpt`).
- **Training data**: Trained on the `particulate_articraft_clean` split combining PartNet-Mobility, GRScenes, and Articraft (filtered for degenerate joint limits). Evaluation benchmarks (`partnet_test`, `lightwheel`, `acd_test`) are never seen during training.
- **License**: Released under the MIT License for code and research use. Upstream training corpora and PartField weights carry their own terms; please verify compatibility before commercial use.

## Citation

```bibtex
@article{Martinez2026Pantin,
  title={Pantin: Predicting 3D Articulations From Continuous Representations},
  author={Louis Martinez and Maks Ovsjanikov},
  journal={arXiv preprint arXiv:2612.27679},
  year={2026},
  url={https://arxiv.org/abs/2612.27679}
}
```
