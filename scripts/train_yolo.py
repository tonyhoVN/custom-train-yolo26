#!/usr/bin/env python3
"""Train YOLO on prepared dataset and export final checkpoint."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLO using a YAML config file."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("scripts/train_yolo.yaml"),
        help="Path to training config YAML.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.config.exists():
        raise FileNotFoundError(f"Config file not found: {args.config}")

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    data = Path(cfg.get("data", "dataset/yolo/data.yaml")).resolve()
    model_path = Path(cfg.get("model", "weight/yolo26n.pt")).resolve()
    output_weight = Path(cfg.get("output_weight", "weight/custom_model.pt")).resolve()
    project = Path(cfg.get("project", "weight/runs")).resolve()
    name = cfg.get("name", "custom_yolo26")
    epochs = int(cfg.get("epochs", 100))
    imgsz = int(cfg.get("imgsz", 640))
    batch = int(cfg.get("batch", 16))
    device = str(cfg.get("device", "0"))

    if not data.exists():
        raise FileNotFoundError(f"data.yaml not found: {data}")
    if not model_path.exists():
        raise FileNotFoundError(f"model checkpoint not found: {model_path}")

    project.mkdir(parents=True, exist_ok=True)
    output_weight.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path))
    results = model.train(
        data=str(data),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(project),
        name=name,
        # Keep only flip + lighting augmentation.
        fliplr=float(cfg.get("fliplr", 0.5)),
        flipud=float(cfg.get("flipud", 0.0)),
        hsv_h=float(cfg.get("hsv_h", 0.015)),
        hsv_s=float(cfg.get("hsv_s", 0.7)),
        hsv_v=float(cfg.get("hsv_v", 0.4)),
        # Disable zoom/cut and shape-heavy augmentations.
        scale=float(cfg.get("scale", 0.0)),
        translate=float(cfg.get("translate", 0.0)),
        degrees=float(cfg.get("degrees", 0.0)),
        shear=float(cfg.get("shear", 0.0)),
        perspective=float(cfg.get("perspective", 0.0)),
        mosaic=float(cfg.get("mosaic", 0.0)),
        mixup=float(cfg.get("mixup", 0.0)),
        copy_paste=float(cfg.get("copy_paste", 0.0)),
        cutmix=float(cfg.get("cutmix", 0.0)),
    )

    save_dir = Path(results.save_dir).resolve()
    best_ckpt = save_dir / "weights" / "best.pt"
    last_ckpt = save_dir / "weights" / "last.pt"
    src_ckpt = best_ckpt if best_ckpt.exists() else last_ckpt
    if not src_ckpt.exists():
        raise FileNotFoundError(
            f"No checkpoint found in training output: {best_ckpt} or {last_ckpt}"
        )

    shutil.copy2(src_ckpt, output_weight)
    print(f"Training completed. Saved checkpoint: {output_weight}")
    print(f"Run directory: {save_dir}")


if __name__ == "__main__":
    main()
