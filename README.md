# ViT-Looped-LoRA

A Vision Transformer that reuses a single shared Attention + FeedForward block across multiple loop iterations, with per-loop LoRA adapters. This explores parameter-efficient looping as an alternative to stacking independent transformer blocks.

## Overview

- **Baseline ViT** (`vit.py`): standard ViT with `depth` independent transformer layers (from [lucidrains/vit-pytorch](https://github.com/lucidrains/vit-pytorch)).
- **Looped ViT** (`vit_looped.py`): one shared Attention base and one shared FeedForward base, applied for `depth` loop iterations.
- **Per-loop LoRA adapters** (`vit_looped.py`): every loop has its own low-rank adapters on:
  - Attention query projection (`to_q`)
  - Attention key projection (`to_k`)
  - Attention value projection (`to_v`)
  - Attention output projection (`to_out`)
  - Feed-forward first linear layer (`fc1`)
  - Feed-forward second linear layer (`fc2`)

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
  --output-dir experiments/vit_baseline_5ep \
  --num-workers 16 \
  --image-size 64 \
  --patch-size 8 \
  --dim 192 \
  --depth 12 \
  --heads 3 \
  --dim-head 64 \
  --mlp-dim 768 \
  --epochs 5 \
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
  --output-dir experiments/vit_looped_5ep \
  --num-workers 16 \
  --image-size 64 \
  --patch-size 8 \
  --dim 192 \
  --depth 12 \
  --heads 3 \
  --dim-head 64 \
  --mlp-dim 768 \
  --epochs 5 \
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

The looped model uses approximately **84.3% fewer parameters** than the baseline while retaining per-loop specialization through LoRA adapters.

## Results

5 epochs on `archive/` (130,000 training images, 5,000 validation images), single seed `42`, same hyperparameters for both models:

| Epoch | Baseline train acc | Baseline val top-1 | Baseline val top-5 | Looped train acc | Looped val top-1 | Looped val top-5 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7.95% | 15.26% | 40.28% | 6.73% | 13.06% | 35.06% |
| 2 | 18.13% | 22.94% | 51.32% | 15.63% | 20.66% | 46.88% |
| 3 | 24.97% | 28.24% | 57.56% | 21.98% | 25.58% | 53.28% |
| 4 | 30.17% | 32.56% | 62.80% | 26.69% | 29.10% | 57.96% |
| 5 | 33.33% | 33.80% | 64.18% | 29.35% | 30.44% | 59.76% |

Best validation top-1 after 5 epochs:

- Baseline ViT: **33.80%**
- Looped ViT: **30.44%**

Both models were still improving at epoch 5. These results are from a single seed and a short low-resolution run (`64×64`), so they should be treated as an initial comparison rather than a definitive benchmark.


## Notes

- LoRA `lora_B` matrices are initialized to zero, so each adapter starts as a no-op and the looped model begins from the shared base transformation.
- The shared attention QKV projection is fused into one `Linear(dim, inner_dim * 3, bias=False)` while per-loop residuals are applied independently to Q, K, and V outputs.
- The looped model shares normalization layers and base projections across loops; only the LoRA adapter parameters differ between loops.
- `train_looped.py` reuses dataset, optimizer, scheduler, evaluation, and checkpoint helpers from `train.py`.

## Attribution

`vit.py` is adapted from [lucidrains/vit-pytorch](https://github.com/lucidrains/vit-pytorch) by Phil Wang, licensed under the MIT License.

## License

MIT
