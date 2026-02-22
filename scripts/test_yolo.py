#!/usr/bin/env python3
"""Run YOLO inference on test images and save visualized results."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inference on test images and save annotated outputs."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("weight/custom_model.pt"),
        help="Path to trained model checkpoint.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("dataset/yolo/test/images"),
        help="Folder containing test images.",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help='Inference device, e.g. "0" or "cpu".',
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/predict/custom_model_test"),
        help="Directory to save annotated prediction images.",
    )
    parser.add_argument(
        "--save-txt",
        action="store_true",
        help="Also save prediction labels (.txt).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")
    if not args.source.exists():
        raise FileNotFoundError(f"Test image folder not found: {args.source}")

    image_files = [
        p
        for p in sorted(args.source.glob("*"))
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    ]
    if not image_files:
        raise FileNotFoundError(f"No images found in: {args.source}")

    # Force an absolute output target to avoid nested runs/detect/... paths.
    output_dir = args.output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(args.model))
    results = model.predict(
        source=str(args.source),
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=True,
        save_txt=args.save_txt,
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True,
    )
    actual_save_dir = Path(model.predictor.save_dir).resolve()
    if actual_save_dir != output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        for item in actual_save_dir.iterdir():
            target = output_dir / item.name
            if target.exists():
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
            shutil.move(str(item), str(target))
        if actual_save_dir.exists():
            shutil.rmtree(actual_save_dir, ignore_errors=True)

    print(f"Model: {args.model}")
    print(f"Input images: {len(image_files)}")
    print(f"Predictions returned: {len(results)}")
    print(f"Saved visual results to: {output_dir}")


if __name__ == "__main__":
    main()
