#!/usr/bin/env python3
"""
Train the looped Vision Transformer from vit_looped.py on archive/.

The model shares one Attention base and one FeedForward base across `depth`
loop iterations. Each loop gets its own pre-LayerNorm parameters and low-rank
adapters for attention (query, key, value projections and to_out) and
feed-forward (fc1 and fc2). The final mlp_head has no adapter.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from train import (
    ImageClassificationDataset,
    build_optimizer,
    build_scheduler,
    build_transforms,
    evaluate,
    load_classes,
    maybe_limit,
    save_checkpoint,
    seed_everything,
)
from vit_looped import LoopedViT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the looped ViT model from vit_looped.py on archive/.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data
    parser.add_argument("--data-dir", type=str, default="archive",
                        help="Dataset root containing Labels.json, train.X*/ and val.X/")
    parser.add_argument("--output-dir", type=str, default="checkpoints_looped",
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
    parser.add_argument("--depth", type=int, default=12,
                        help="Number of loop iterations")
    parser.add_argument("--heads", type=int, default=6,
                        help="Number of attention heads")
    parser.add_argument("--dim-head", type=int, default=64,
                        help="Dimension per attention head")
    parser.add_argument("--mlp-dim", type=int, default=1536,
                        help="Hidden dimension of the feed-forward network")
    parser.add_argument("--pool", type=str, default="cls", choices=["cls", "mean"])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--emb-dropout", type=float, default=0.0)

    # LoRA / looped-specific
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--freeze-base", action="store_true",
                        help="Freeze the shared Attention/FeedForward base and final norm")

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

    from contextlib import nullcontext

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

    # Model
    model = LoopedViT(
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
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        freeze_base=args.freeze_base,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] LoopedViT params={num_params / 1e6:.2f}M "
          f"(trainable={num_trainable / 1e6:.2f}M, loops={args.depth}, "
          f"dim={args.dim}, heads={args.heads}, mlp_dim={args.mlp_dim}, "
          f"lora_rank={args.lora_rank}, lora_alpha={args.lora_alpha}, "
          f"pool={args.pool}, freeze_base={args.freeze_base})")

    # Loss / optimiser / scheduler
    train_criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    val_criterion = nn.CrossEntropyLoss()

    optimizer = build_optimizer(model, args.lr, args.weight_decay)

    steps_per_epoch = max(1, (len(train_loader) + args.grad_accum - 1) // args.grad_accum)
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
        except Exception:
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

            batch_size = images.size(0)
            with torch.no_grad():
                running_loss += loss.item() * batch_size
                seen += batch_size
                correct += (logits.detach().float().argmax(dim=1) == targets).sum().item()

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

        save_checkpoint(
            output_dir / "vit_looped_last.pt", epoch, model, optimizer, scheduler,
            scaler, best_val_acc, args, wnids,
        )

        if is_best:
            save_checkpoint(
                output_dir / "vit_looped_best.pt", epoch, model, optimizer, scheduler,
                scaler, best_val_acc, args, wnids,
            )
            print(f"  -> new best val top1: {100.0 * best_val_acc:.2f}% "
                  f"(saved {output_dir / 'vit_looped_best.pt'})")

    print(f"Done. Best val top1: {100.0 * best_val_acc:.2f}%")


if __name__ == "__main__":
    main()
