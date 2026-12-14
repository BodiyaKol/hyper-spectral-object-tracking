"""Train a shared HSI adapter across one or more sensor datasets."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hsi_tracking.training import discover_training_sequences, train_universal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vis", "nir", "rednir"):
        parser.add_argument(f"--{name}-dir", type=Path)
        parser.add_argument(f"--val-{name}-dir", type=Path)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--vipt-root", type=Path, default=PROJECT_ROOT / "third_party" / "ViPT")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    train_items, val_items = [], []
    for name, sensor in (("vis", "VIS"), ("nir", "NIR"), ("rednir", "RedNIR")):
        root = getattr(args, f"{name}_dir")
        val_root = getattr(args, f"val_{name}_dir")
        if root is not None:
            train_root = root / "train" if (root / "train").is_dir() else root
            train_items.extend((path, sensor) for path in discover_training_sequences(train_root))
            if val_root is None and train_root != root and (root / "val").is_dir():
                val_root = root / "val"
        if val_root is not None:
            val_items.extend((path, sensor) for path in discover_training_sequences(val_root))
    if not train_items:
        parser.error("At least one sensor training directory is required")
    return train_universal(
        train_items,
        base_checkpoint=args.base_checkpoint,
        output_dir=args.output_dir,
        val_items=val_items,
        vipt_root=args.vipt_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_hours=args.max_hours,
        max_steps=args.max_steps,
        num_workers=args.num_workers,
        device=args.device,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()