"""Build an Ultralytics 8-corner pose dataset from RGB/instance/6D renders."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from monocular_geometry import (
    BOX_CORNER_NAMES,
    BOX_CORNER_OKS_SIGMAS,
    ROOT,
    camera_matrix,
    load_pose_catalog,
    model_box_keypoints,
    project_points,
)


def root_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def mask_bbox(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    height, width = mask.shape
    xmin, xmax = float(xs.min()), float(xs.max() + 1)
    ymin, ymax = float(ys.min()), float(ys.max() + 1)
    return (
        ((xmin + xmax) / 2.0) / width,
        ((ymin + ymax) / 2.0) / height,
        (xmax - xmin) / width,
        (ymax - ymin) / height,
    )


def pose_label(metadata: dict, instance: dict, mask: np.ndarray,
               models: dict[int, dict]) -> str | None:
    class_id = int(instance["class_id"])
    bbox = mask_bbox(mask == int(instance["mask_id"]))
    if bbox is None:
        return None
    transform = np.asarray(instance["pose"]["transform_model_m_to_camera_m"], dtype=np.float64)
    keypoints_m = model_box_keypoints(models[class_id])
    pixels, depth = project_points(keypoints_m, transform, camera_matrix(metadata["camera"]))
    height = int(metadata["camera"]["height"])
    width = int(metadata["camera"]["width"])
    values: list[str] = [str(class_id), *(f"{value:.6f}" for value in bbox)]
    for (x, y), z in zip(pixels, depth):
        inside = bool(z > 0 and np.isfinite(x) and np.isfinite(y) and 0 <= x < width and 0 <= y < height)
        if inside:
            values.extend((f"{x / width:.6f}", f"{y / height:.6f}", "2"))
        else:
            values.extend(("0.000000", "0.000000", "0"))
    return " ".join(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/demo_3d_v1/raw")
    parser.add_argument("--output", default="data/demo_monocular_pose_v1/yolo_pose")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    raw = root_path(args.raw)
    output = root_path(args.output)
    if not 0 < args.val_ratio < 1:
        raise SystemExit("--val-ratio must be between 0 and 1")
    if args.clean and output.exists():
        shutil.rmtree(output)
    metadata_files = sorted((raw / "meta").glob("*.json"))
    if not metadata_files:
        raise SystemExit(f"No metadata files found under {raw / 'meta'}")
    models = load_pose_catalog()
    rng = random.Random(args.seed)
    sample_ids = list(range(len(metadata_files)))
    rng.shuffle(sample_ids)
    validation_ids = set(sample_ids[:max(1, round(len(sample_ids) * args.val_ratio))])
    stats = {
        "images": {"train": 0, "val": 0},
        "instances": {"train": 0, "val": 0},
        "skipped_instances": 0,
        "seed": args.seed,
        "val_ratio": args.val_ratio,
    }
    for index, meta_path in enumerate(metadata_files):
        split = "val" if index in validation_ids else "train"
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        image_path = raw / "images" / f"{meta_path.stem}.png"
        mask_path = raw / "masks" / f"{meta_path.stem}.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if not image_path.is_file() or mask is None:
            raise ValueError(f"Missing image or mask for {meta_path.name}")
        lines: list[str] = []
        for instance in metadata["instances"]:
            line = pose_label(metadata, instance, mask, models)
            if line is None:
                stats["skipped_instances"] += 1
            else:
                lines.append(line)
        if not lines:
            continue
        image_out = output / "images" / split / image_path.name
        label_out = output / "labels" / split / f"{meta_path.stem}.txt"
        image_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, image_out)
        label_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        stats["images"][split] += 1
        stats["instances"][split] += len(lines)
    class_names = {class_id: item["name"] for class_id, item in sorted(models.items())}
    try:
        dataset_root = output.relative_to(ROOT).as_posix()
    except ValueError:
        dataset_root = output.as_posix()
    config = {
        "path": dataset_root,
        "train": "images/train",
        "val": "images/val",
        "kpt_shape": [len(BOX_CORNER_NAMES), 3],
        # Virtual CAD-box corners can initially be far from their targets on small objects.
        # A wider OKS sigma avoids an almost-flat saturated keypoint loss; metric quality is
        # judged separately with PnP translation/rotation error.
        "kpt_oks_sigmas": list(BOX_CORNER_OKS_SIGMAS),
        "names": class_names,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "data.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    (output / "counts.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps({"dataset": str(output), **stats}, indent=2))


if __name__ == "__main__":
    main()
