# ViT-Looped-LoRA

A Vision Transformer that reuses a single shared Attention + FeedForward block across multiple loop iterations, with per-loop LoRA adapters. This explores parameter-efficient looping as an alternative to stacking independent transformer blocks.

## Overview

- **Baseline ViT** (`vit.py`): standard ViT with `depth` independent transformer layers (from [lucidrains/vit-pytorch](https://github.com/lucidrains/vit-pytorch)).
- **Looped ViT** (`vit_looped.py`): one shared Attention base and one shared FeedForward base, applied for `depth` loop iterations.
- **Per-loop LoRA and LayerNorm** (`vit_looped.py`): every loop has:
  - Its own attention pre-LayerNorm weight/bias
  - Its own feed-forward pre-LayerNorm weight/bias
  - Low-rank adapters on the attention query projection (`to_q`)
  - Low-rank adapters on the attention key projection (`to_k`)
  - Low-rank adapters on the attention value projection (`to_v`)
  - Low-rank adapters on the attention output projection (`to_out`)
  - Low-rank adapters on the feed-forward first linear layer (`fc1`)
  - Low-rank adapters on the feed-forward second linear layer (`fc2`)

The shared base weights are reused at every iteration, while each loop learns its own low-rank residual updates. The final classifier head has no adapter.

## Repository Structure

```text
.
├── vit.py                 # Baseline Vision Transformer
├── vit_looped.py          # Looped Vision Transformer with per-loop LoRA adapters
├── train.py               # Training script for baseline ViT
├── train_looped.py        # Training script for looped ViT
├── archive/               # Image dataset root (not necessarily tracked)
├── experiments/           # Logs, histories, and checkpoints from runs
├── checkpoints/           # Default output directory for train.py
└── README.md
```

## Dataset

The dataset used in these experiments is **ImageNet100** from Kaggle:

https://www.kaggle.com/datasets/ambityga/imagenet100

The training scripts expect the dataset under `archive/`:

```text
archive/
├── Labels.json            # {wnid: class description} for all classes
├── train.X1/              # Training images grouped by wnid
├── train.X2/
├── train.X3/
├── train.X4/
└── val.X/                 # Validation images grouped by wnid
```

Each split directory contains one subdirectory per `wnid`, and each class directory contains image files.

## Requirements

- Python 3.10+
- PyTorch with CUDA support (optional; CUDA is used automatically when available)
- `torchvision`
- `einops`
- `Pillow`
- `tqdm`

Install the Python dependencies with:

```bash
pip install torch torchvision einops pillow tqdm
```

## Training

### Baseline ViT

```bash
python3 train.py \
  --data-dir archive \
  --output-dir experiments/vit_baseline_20ep \
  --num-workers 16 \
  --image-size 64 \
  --patch-size 8 \
  --dim 192 \
  --depth 12 \
  --heads 3 \
  --dim-head 64 \
  --mlp-dim 768 \
  --epochs 20 \
  --batch-size 128 \
  --lr 5e-4 \
  --weight-decay 0.05 \
  --warmup-epochs 1.0 \
  --min-lr-ratio 0.01 \
  --label-smoothing 0.1 \
  --grad-clip 1.0 \
  --seed 42
```

### Looped ViT

```bash
python3 train_looped.py \
  --data-dir archive \
  --output-dir experiments/vit_looped_20ep \
  --num-workers 16 \
  --image-size 64 \
  --patch-size 8 \
  --dim 192 \
  --depth 12 \
  --heads 3 \
  --dim-head 64 \
  --mlp-dim 768 \
  --epochs 20 \
  --batch-size 128 \
  --lr 5e-4 \
  --weight-decay 0.05 \
  --warmup-epochs 1.0 \
  --min-lr-ratio 0.01 \
  --label-smoothing 0.1 \
  --grad-clip 1.0 \
  --seed 42 \
  --lora-rank 8 \
  --lora-alpha 16.0 \
  --lora-dropout 0.0
```

Optional looped-model flags:

| Flag | Description |
|---|---|
| `--lora-rank` | LoRA rank per loop (default: `8`) |
| `--lora-alpha` | LoRA scaling alpha (default: `16.0`) |
| `--lora-dropout` | Dropout applied inside each LoRA adapter (default: `0.0`) |
| `--freeze-base` | Freeze the shared attention, feed-forward, and final norm weights |
| `--resume` | Resume from a saved checkpoint |

## Parameters

With the configuration above:

| Model | Parameters |
|---|---:|
| Baseline ViT | 5.40M |
| Looped ViT | 0.85M |

The looped model uses approximately **84.2% fewer parameters** than the baseline while retaining per-loop specialization through LoRA adapters and per-loop LayerNorms.

## Results

20 epochs on ImageNet100 via `archive/` (130,000 training images, 5,000 validation images), single seed `42`, same hyperparameters for both models:

| Epoch | Baseline train acc | Baseline val top-1 | Baseline val top-5 | Looped train acc | Looped val top-1 | Looped val top-5 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7.95% | 15.26% | 40.28% | 6.73% | 13.10% | 34.90% |
| 2 | 18.01% | 22.66% | 50.96% | 15.52% | 20.40% | 46.30% |
| 3 | 23.89% | 25.58% | 55.78% | 21.18% | 23.98% | 52.02% |
| 4 | 27.74% | 29.50% | 59.24% | 25.21% | 27.06% | 56.24% |
| 5 | 30.77% | 33.50% | 63.04% | 28.20% | 30.10% | 59.74% |
| 6 | 33.86% | 34.96% | 65.70% | 31.14% | 33.18% | 63.32% |
| 7 | 36.49% | 37.62% | 68.16% | 33.27% | 33.96% | 64.26% |
| 8 | 39.31% | 39.98% | 70.66% | 35.48% | 36.36% | 67.16% |
| 9 | 41.68% | 42.76% | 71.98% | 37.44% | 38.56% | 68.36% |
| 10 | 44.13% | 44.02% | 74.02% | 39.62% | 39.60% | 70.34% |
| 11 | 46.32% | 45.04% | 75.08% | 41.09% | 41.16% | 70.88% |
| 12 | 48.25% | 47.06% | 75.52% | 42.70% | 42.42% | 71.46% |
| 13 | 50.27% | 48.04% | 76.66% | 44.03% | 43.54% | 72.72% |
| 14 | 51.95% | 49.30% | 77.72% | 45.49% | 44.34% | 73.96% |
| 15 | 53.34% | 50.24% | 78.22% | 46.38% | 45.26% | 74.30% |
| 16 | 54.72% | 50.96% | 78.84% | 47.30% | 46.22% | 74.86% |
| 17 | 55.66% | 51.52% | 79.28% | 48.07% | 46.04% | 75.30% |
| 18 | 56.42% | 51.84% | 79.46% | 48.70% | 46.38% | 75.30% |
| 19 | 56.91% | 52.34% | 79.34% | 48.97% | 46.34% | 75.50% |
| 20 | 57.22% | 52.14% | 79.48% | 49.04% | 46.70% | 75.50% |

| Metric | Baseline ViT | Looped ViT |
|---|---:|---:|
| Parameters | 5.40M | 0.85M |
| Best val top-1 | **52.34%** (epoch 19) | **46.70%** (epoch 20) |
| Final val top-1 | 52.14% | 46.70% |
| Final val top-5 | 79.48% | 75.50% |
| Final train accuracy | 57.22% | 49.04% |
| Final train loss | 2.1468 | 2.4404 |
| Final val loss | 1.8441 | 2.0737 |

### Conclusion

- The validation top-1 gap was about 3.4 percentage points at epoch 5, grew to about 5.6 points by epoch 20.
- Adding per-loop attention and feed-forward LayerNorm parameters alone did not close the gap: looped best val top-1 was 46.70% versus 46.94% without per-loop LayerNorm.
- Both models were still improving slowly at epoch 20, but the looped model did not catch up.
- The looped model also has lower training accuracy (49.04% vs 57.22%), suggesting a capacity/underfitting gap rather than a generalization gap.
- These results are from a single seed at `64×64`; the looped model uses approximately 84.2% fewer parameters than the baseline.

## Notes

- LoRA `lora_B` matrices are initialized to zero, so each adapter starts as a no-op and the looped model begins from the shared base transformation.
- The shared attention QKV projection is fused into one `Linear(dim, inner_dim * 3, bias=False)` while per-loop residuals are applied independently to Q, K, and V outputs.
- Each loop has its own attention and feed-forward pre-LayerNorm parameters; the remaining base projections and final norm are shared across loops.
- `train_looped.py` reuses dataset, optimizer, scheduler, evaluation, and checkpoint helpers from `train.py`.

## Attribution

`vit.py` is adapted from [lucidrains/vit-pytorch](https://github.com/lucidrains/vit-pytorch) by Phil Wang, licensed under the MIT License.

## License

MIT
