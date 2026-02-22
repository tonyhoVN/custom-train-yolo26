#!/usr/bin/env python3
"""Prepare YOLO dataset from run-wise transfer results."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2

RAW_PREFIX = "/home/aurora/ycb_pybullet_ros2_docker/utils/"


@dataclass
class Annotation:
    class_name: str
    bbox: List[float]
    mask_path: Optional[Path]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert run-wise detection+segmentation JSON into YOLO dataset."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("dataset"),
        help="Path containing run*/ folders.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("dataset/yolo"),
        help="Output dataset root. Will contain train/ val/ test/ and data.yaml.",
    )
    parser.add_argument(
        "--label-format",
        choices=["segment", "detect"],
        default="segment",
        help="Use segmentation polygons or bbox labels.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def strip_prefix(path_str: str) -> str:
    if path_str.startswith(RAW_PREFIX):
        return path_str[len(RAW_PREFIX) :]
    return path_str


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def normalize_bbox(
    bbox: List[float], img_w: int, img_h: int
) -> Optional[Tuple[float, float, float, float]]:
    if len(bbox) != 4:
        return None
    x1, y1, x2, y2 = bbox
    x1 = clamp(float(x1), 0.0, float(img_w))
    x2 = clamp(float(x2), 0.0, float(img_w))
    y1 = clamp(float(y1), 0.0, float(img_h))
    y2 = clamp(float(y2), 0.0, float(img_h))
    if x2 <= x1 or y2 <= y1:
        return None
    xc = ((x1 + x2) / 2.0) / img_w
    yc = ((y1 + y2) / 2.0) / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return xc, yc, w, h


def polygon_from_mask(mask_path: Path, img_w: int, img_h: int) -> Optional[List[float]]:
    if not mask_path.exists():
        return None
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 3:
        return None
    polygon: List[float] = []
    for pt in contour.reshape(-1, 2):
        x = clamp(float(pt[0]) / img_w, 0.0, 1.0)
        y = clamp(float(pt[1]) / img_h, 0.0, 1.0)
        polygon.extend([x, y])
    if len(polygon) < 6:
        return None
    return polygon


def format_line(values: List[float]) -> str:
    return " ".join(f"{v:.6f}" for v in values)


def resolve_mask_path(
    obj_dir: Path, frame_id: Optional[int], mask_path_str: Optional[str]
) -> Optional[Path]:
    if frame_id is not None:
        candidate = obj_dir / f"color_{frame_id}_mask.png"
        if candidate.exists():
            return candidate
    if mask_path_str:
        rel_mask = strip_prefix(mask_path_str)
        rel_path = Path(rel_mask)
        candidate = obj_dir / rel_path.name
        if candidate.exists():
            return candidate
        stem = rel_path.stem
        if stem.startswith("mask_"):
            try:
                idx = int(stem.split("_")[-1])
                candidate = obj_dir / f"color_{idx}_mask.png"
                if candidate.exists():
                    return candidate
            except ValueError:
                pass
    return None


def discover_annotations(dataset_root: Path) -> Tuple[Dict[Tuple[str, str], List[Annotation]], Dict[Tuple[str, str], Path], List[str]]:
    by_image: Dict[Tuple[str, str], List[Annotation]] = {}
    image_paths: Dict[Tuple[str, str], Path] = {}
    class_names = set()

    json_files = sorted(
        dataset_root.glob("run*/saved_transfer_results_*/detections_transfer.json")
    )
    for json_path in json_files:
        run_dir = json_path.parents[1]
        run_name = run_dir.name
        obj_dir = json_path.parent
        with json_path.open("r", encoding="utf-8") as f:
            entries = json.load(f)
        if not isinstance(entries, list):
            continue

        for entry in entries:
            obj_name = entry.get("obj_name")
            bbox = entry.get("bbox")
            image_path_str = entry.get("image_path")
            if not obj_name or not bbox or not image_path_str:
                continue

            rel_image = strip_prefix(image_path_str)
            abs_image = run_dir / rel_image
            if not abs_image.exists():
                alt = run_dir / Path(rel_image).name
                if alt.exists():
                    abs_image = alt
                else:
                    continue

            frame_id = entry.get("frame_id")
            mask_path = resolve_mask_path(obj_dir, frame_id, entry.get("mask_path"))
            image_key = (run_name, rel_image)

            class_names.add(obj_name)
            image_paths[image_key] = abs_image
            by_image.setdefault(image_key, []).append(
                Annotation(class_name=obj_name, bbox=bbox, mask_path=mask_path)
            )

    return by_image, image_paths, sorted(class_names)


def make_split_counts(total: int, train_ratio: float, val_ratio: float, test_ratio: float) -> Tuple[int, int, int]:
    ratio_sum = train_ratio + val_ratio + test_ratio
    if ratio_sum <= 0:
        raise ValueError("Ratios must sum to > 0")
    train_ratio /= ratio_sum
    val_ratio /= ratio_sum
    test_ratio /= ratio_sum

    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)
    test_count = total - train_count - val_count
    if test_count < 0:
        test_count = 0
    return train_count, val_count, test_count


def prepare_output_dirs(output_root: Path) -> None:
    if output_root.exists():
        shutil.rmtree(output_root)
    for split in ["train", "val", "test"]:
        (output_root / split / "images").mkdir(parents=True, exist_ok=True)
        (output_root / split / "labels").mkdir(parents=True, exist_ok=True)


def write_dataset(
    output_root: Path,
    split_map: Dict[str, List[Tuple[str, str]]],
    image_paths: Dict[Tuple[str, str], Path],
    annotations: Dict[Tuple[str, str], List[Annotation]],
    class_to_id: Dict[str, int],
    label_format: str,
) -> Tuple[int, int]:
    exported_images = 0
    exported_labels = 0
    for split, keys in split_map.items():
        img_dir = output_root / split / "images"
        label_dir = output_root / split / "labels"

        for run_name, rel_image in keys:
            src = image_paths[(run_name, rel_image)]
            stem = Path(rel_image).stem
            dst_name = f"{run_name}__{stem}{src.suffix.lower()}"
            dst_img = img_dir / dst_name
            shutil.copy2(src, dst_img)

            img = cv2.imread(str(dst_img))
            if img is None:
                dst_img.unlink(missing_ok=True)
                continue
            img_h, img_w = img.shape[:2]
            lines: List[str] = []
            for ann in annotations[(run_name, rel_image)]:
                class_id = class_to_id[ann.class_name]
                if label_format == "segment":
                    polygon = polygon_from_mask(ann.mask_path, img_w, img_h) if ann.mask_path else None
                    if polygon:
                        lines.append(f"{class_id} {format_line(polygon)}")
                        continue
                bbox = normalize_bbox(ann.bbox, img_w, img_h)
                if bbox:
                    lines.append(f"{class_id} {format_line(list(bbox))}")

            if not lines:
                dst_img.unlink(missing_ok=True)
                continue

            label_path = label_dir / f"{Path(dst_name).stem}.txt"
            label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            exported_images += 1
            exported_labels += len(lines)

    return exported_images, exported_labels


def write_data_yaml(output_root: Path, class_names: List[str]) -> None:
    lines = [
        f"path: {output_root.resolve()}",
        "train: train/images",
        "val: val/images",
        "test: test/images",
        "",
        "names:",
    ]
    for idx, name in enumerate(class_names):
        lines.append(f"  {idx}: {name}")
    (output_root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    annotations, image_paths, class_names = discover_annotations(args.dataset_root)
    if not annotations:
        raise SystemExit("No annotations found. Check dataset root and JSON structure.")

    keys = sorted(annotations.keys())
    rng = random.Random(args.seed)
    rng.shuffle(keys)

    train_count, val_count, _ = make_split_counts(
        len(keys), args.train_ratio, args.val_ratio, args.test_ratio
    )
    train_keys = keys[:train_count]
    val_keys = keys[train_count : train_count + val_count]
    test_keys = keys[train_count + val_count :]
    split_map = {"train": train_keys, "val": val_keys, "test": test_keys}

    class_to_id = {name: idx for idx, name in enumerate(class_names)}

    prepare_output_dirs(args.output_root)
    exported_images, exported_labels = write_dataset(
        output_root=args.output_root,
        split_map=split_map,
        image_paths=image_paths,
        annotations=annotations,
        class_to_id=class_to_id,
        label_format=args.label_format,
    )
    write_data_yaml(args.output_root, class_names)

    print(f"Unique images: {len(keys)}")
    print(f"Classes ({len(class_names)}): {class_names}")
    print(
        f"Split sizes -> train: {len(train_keys)}, val: {len(val_keys)}, test: {len(test_keys)}"
    )
    print(f"Exported images: {exported_images}")
    print(f"Exported labels: {exported_labels}")
    print(f"Wrote YAML: {args.output_root / 'data.yaml'}")


if __name__ == "__main__":
    main()
