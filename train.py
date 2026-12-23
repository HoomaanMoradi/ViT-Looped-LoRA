#!/usr/bin/env python3
"""
Train the Vision Transformer from vit.py on the dataset in archive/.

Dataset layout:
    archive/
        Labels.json                 # {wnid: class description} for the 100 classes
        train.X1/  train.X2/ ...    # training images grouped by wnid (4 shards)
        val.X/                      # validation images grouped by wnid

Example (quick run on a smaller image size):
    python3 train.py --epochs 5 --image-size 128 --batch-size 64

Example (standard ViT-Base config, batch size kept small for an 8 GB GPU):
    python3 train.py --dim 768 --depth 12 --heads 12 --mlp-dim 3072 \
        --batch-size 32 --grad-accum 2 --epochs 30
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

from vit import ViT

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the ViT model from vit.py on archive/.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data
    parser.add_argument("--data-dir", type=str, default="archive",
                        help="Dataset root containing Labels.json, train.X*/ and val.X/")
    parser.add_argument("--output-dir", type=str, default="checkpoints",
                        help="Directory for checkpoints and history.json")
    parser.add_argument("--num-workers", type=int, default=8,
                        help="DataLoader worker processes")
    parser.add_argument("--limit-train", type=int, default=None,
                        help="Optional: use only this many random training images")
    parser.add_argument("--limit-val", type=int, default=None,
                        help="Optional: use only this many random validation images")

    # Model
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--dim", type=int, default=384,
                        help="Token embedding dimension")
    parser.add_argument("--depth", type=int, default=6,
                        help="Number of transformer blocks")
    parser.add_argument("--heads", type=int, default=6,
                        help="Number of attention heads")
    parser.add_argument("--dim-head", type=int, default=64,
                        help="Dimension per attention head")
    parser.add_argument("--mlp-dim", type=int, default=1536,
                        help="Hidden dimension of the feed-forward network")
    parser.add_argument("--pool", type=str, default="cls", choices=["cls", "mean"])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--emb-dropout", type=float, default=0.0)

    # Optimisation
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1,
                        help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--min-lr-ratio", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--randaugment", action="store_true",
                        help="Apply RandAugment during training")

    # Runtime
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true",
                        help="Disable mixed precision")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to a checkpoint to resume from")

    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_classes(data_dir: Path):
    """Return sorted wnids, wnid -> index map, and the raw Labels.json dict."""
    labels_path = data_dir / "Labels.json"
    if not labels_path.is_file():
        raise FileNotFoundError(f"Labels.json not found at {labels_path}")

    with open(labels_path, "r", encoding="utf-8") as f:
        labels = json.load(f)

    wnids = sorted(labels.keys())
    class_to_idx = {wnid: idx for idx, wnid in enumerate(wnids)}
    return wnids, class_to_idx, labels


class ImageClassificationDataset(Dataset):
    """Indexes images from one or more split directories grouped by wnid."""

    IMAGE_EXTENSIONS = (".jpeg", ".jpg", ".png", ".bmp", ".webp")

    def __init__(self, data_dir: Path, splits, class_to_idx, transform=None):
        self.transform = transform
        self.samples = []   # file paths
        self.targets = []   # integer labels
        self.class_to_idx = class_to_idx

        for split in splits:
            split_dir = data_dir / split
            if not split_dir.is_dir():
                continue

            for wnid in sorted(os.listdir(split_dir)):
                class_dir = split_dir / wnid
                if not class_dir.is_dir():
                    continue
                if wnid not in class_to_idx:
                    raise ValueError(f"Class directory {wnid!r} in {split} is not in Labels.json")

                label = class_to_idx[wnid]
                with os.scandir(class_dir) as entries:
                    paths = sorted(
                        entry.path
                        for entry in entries
                        if entry.is_file() and entry.name.lower().endswith(self.IMAGE_EXTENSIONS)
                    )
                self.samples.extend(paths)
                self.targets.extend([label] * len(paths))

        if not self.samples:
            raise RuntimeError(f"No images found under {data_dir} for splits {list(splits)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path = self.samples[index]
        with Image.open(path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.targets[index]


def build_transforms(image_size: int, use_randaugment: bool):
    if use_randaugment:
        train_ops = [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.2, 1.0),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.RandomHorizontalFlip(),
        ]
    else:
        train_ops = [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.2, 1.0),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(),
        ]

    train_transform = transforms.Compose([
        *train_ops,
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(
            int(round(image_size / 0.875)),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_transform, val_transform


def maybe_limit(dataset: Dataset, limit: int | None, seed: int, name: str) -> Dataset:
    if limit is None or limit >= len(dataset):
        return dataset
    rng = random.Random(seed)
    indices = rng.sample(range(len(dataset)), limit)
    print(f"[data] limiting {name} to {len(indices)} of {len(dataset)} images")
    return Subset(dataset, indices)


# ---------------------------------------------------------------------------
# Model / optimisation helpers
# ---------------------------------------------------------------------------

def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # No weight decay for biases and 1-D parameters (LayerNorm scales/shifts)
        if param.ndim < 2 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )


def build_scheduler(optimizer, total_steps: int, warmup_steps: int, min_lr_ratio: float):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / denom))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def save_checkpoint(path: Path, epoch: int, model, optimizer, scheduler, scaler,
                    best_val_acc: float, args: argparse.Namespace, wnids):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_val_acc": best_val_acc,
            "args": vars(args),
            "wnids": wnids,
        },
        path,
    )


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, criterion, device, autocast_ctx, desc="val"):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    top1_correct = 0
    top5_correct = 0

    pbar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with autocast_ctx():
            logits = model(images)
            loss = criterion(logits, targets)

        logits = logits.float()
        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        k = min(5, logits.size(1))
        topk_pred = logits.topk(k, dim=1).indices
        top1_correct += (topk_pred[:, 0] == targets).sum().item()
        top5_correct += (topk_pred == targets.unsqueeze(1)).any(dim=1).sum().item()

        pbar.set_postfix(
            loss=f"{total_loss / max(1, total_samples):.4f}",
            top1=f"{100.0 * top1_correct / max(1, total_samples):.2f}%",
        )

    n = max(1, total_samples)
    return total_loss / n, top1_correct / n, top5_correct / n


def main():
    args = parse_args()
    seed_everything(args.seed)

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Device / mixed precision
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    use_amp = device.type == "cuda" and not args.no_amp
    if use_amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        amp_dtype = torch.float16

    scaler = torch.amp.GradScaler(
        "cuda", enabled=(use_amp and amp_dtype == torch.float16)
    )

    def autocast_ctx():
        if not use_amp:
            return nullcontext()
        return torch.amp.autocast(device_type=device.type, dtype=amp_dtype)

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Dataset
    wnids, class_to_idx, labels = load_classes(data_dir)
    num_classes = len(wnids)

    train_splits = sorted(
        p.name for p in data_dir.iterdir() if p.is_dir() and p.name.startswith("train.")
    )
    if not train_splits:
        raise RuntimeError(f"No train.* directories found in {data_dir}")

    if (data_dir / "val.X").is_dir():
        val_splits = ["val.X"]
    else:
        val_splits = sorted(
            p.name for p in data_dir.iterdir() if p.is_dir() and p.name.startswith("val")
        )
    if not val_splits:
        raise RuntimeError(f"No validation directory found in {data_dir}")

    train_transform, val_transform = build_transforms(args.image_size, args.randaugment)

    train_dataset = ImageClassificationDataset(
        data_dir, train_splits, class_to_idx, transform=train_transform
    )
    val_dataset = ImageClassificationDataset(
        data_dir, val_splits, class_to_idx, transform=val_transform
    )
    train_dataset = maybe_limit(train_dataset, args.limit_train, args.seed, "train")
    val_dataset = maybe_limit(val_dataset, args.limit_val, args.seed + 1, "val")

    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)

    loader_kwargs = dict(
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=(len(train_dataset) >= args.batch_size),
        generator=loader_generator,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    print(f"[data] device={device}, classes={num_classes}, "
          f"train={len(train_dataset)} ({len(train_loader)} batches), "
          f"val={len(val_dataset)} ({len(val_loader)} batches)")
    print(f"[data] train splits={train_splits}, val splits={val_splits}")

    # Model (imported from vit.py)
    model = ViT(
        image_size=args.image_size,
        patch_size=args.patch_size,
        num_classes=num_classes,
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
        dim_head=args.dim_head,
        mlp_dim=args.mlp_dim,
        pool=args.pool,
        channels=3,
        dropout=args.dropout,
        emb_dropout=args.emb_dropout,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"[model] ViT params={num_params / 1e6:.2f}M "
          f"(dim={args.dim}, depth={args.depth}, heads={args.heads}, "
          f"mlp_dim={args.mlp_dim}, pool={args.pool})")

    # Loss / optimiser / scheduler
    train_criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    val_criterion = nn.CrossEntropyLoss()

    optimizer = build_optimizer(model, args.lr, args.weight_decay)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(round(steps_per_epoch * args.warmup_epochs))
    scheduler = build_scheduler(optimizer, total_steps, warmup_steps, args.min_lr_ratio)

    # Resume
    start_epoch = 0
    best_val_acc = 0.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if checkpoint.get("scaler") is not None and scaler.is_enabled():
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_acc = float(checkpoint.get("best_val_acc", 0.0))
        print(f"[resume] loaded {args.resume}, starting at epoch {start_epoch + 1}, "
              f"best val acc={100.0 * best_val_acc:.2f}%")

    # Training loop
    history_path = output_dir / "history.json"
    history = []
    if args.resume and history_path.is_file():
        try:
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)
            history = [h for h in history if h.get("epoch", 0) <= start_epoch]
        except (json.JSONDecodeError, OSError):
            history = []

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_start = time.time()

        running_loss = 0.0
        seen = 0
        correct = 0

        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{args.epochs} [train]",
            dynamic_ncols=True,
        )

        for step, (images, targets) in enumerate(pbar):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with autocast_ctx():
                logits = model(images)
                loss = train_criterion(logits, targets)

            # Statistics (before dividing loss for gradient accumulation)
            batch_size = images.size(0)
            with torch.no_grad():
                running_loss += loss.item() * batch_size
                seen += batch_size
                correct += (logits.detach().float().argmax(dim=1) == targets).sum().item()

            # Backward (scale loss by 1/grad_accum)
            (loss / args.grad_accum).backward()

            is_last_batch = (step + 1) == len(train_loader)
            if (step + 1) % args.grad_accum == 0 or is_last_batch:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                if args.grad_clip and args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            lr = optimizer.param_groups[0]["lr"]
            pbar.set_postfix(
                loss=f"{running_loss / max(1, seen):.4f}",
                acc=f"{100.0 * correct / max(1, seen):.2f}%",
                lr=f"{lr:.2e}",
            )

        train_loss = running_loss / max(1, seen)
        train_acc = correct / max(1, seen)

        val_loss, val_top1, val_top5 = evaluate(
            model,
            val_loader,
            val_criterion,
            device,
            autocast_ctx,
            desc=f"Epoch {epoch + 1}/{args.epochs} [val]",
        )

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - epoch_start

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch + 1:03d}/{args.epochs:03d} | "
            f"train loss {train_loss:.4f} acc {100.0 * train_acc:.2f}% | "
            f"val loss {val_loss:.4f} top1 {100.0 * val_top1:.2f}% "
            f"top5 {100.0 * val_top5:.2f}% | "
            f"lr {lr_now:.2e} | {elapsed:.1f}s"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_top1": val_top1,
            "val_top5": val_top5,
            "lr": lr_now,
            "seconds": elapsed,
        })
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        is_best = val_top1 > best_val_acc
        if is_best:
            best_val_acc = val_top1

        # Save last checkpoint every epoch
        save_checkpoint(
            output_dir / "vit_last.pt", epoch, model, optimizer, scheduler,
            scaler, best_val_acc, args, wnids,
        )

        # Save best checkpoint
        if is_best:
            save_checkpoint(
                output_dir / "vit_best.pt", epoch, model, optimizer, scheduler,
                scaler, best_val_acc, args, wnids,
            )
            print(f"  -> new best val top1: {100.0 * best_val_acc:.2f}% "
                  f"(saved {output_dir / 'vit_best.pt'})")

    print(f"Done. Best val top1: {100.0 * best_val_acc:.2f}%")


if __name__ == "__main__":
    main()
