"""Build isolated instance crops for symmetry-aware CAD rotation regression."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from monocular_geometry import ROOT


def root_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def square_instance_crop(image: np.ndarray, instance_mask: np.ndarray,
                         output_size: int, padding: float, background: int = 114) -> np.ndarray | None:
    ys, xs = np.nonzero(instance_mask)
    if not len(xs):
        return None
    xmin, xmax = int(xs.min()), int(xs.max() + 1)
    ymin, ymax = int(ys.min()), int(ys.max() + 1)
    side = max(2, int(np.ceil(max(xmax - xmin, ymax - ymin) * padding)))
    center_x = (xmin + xmax) / 2.0
    center_y = (ymin + ymax) / 2.0
    left = int(np.floor(center_x - side / 2.0))
    top = int(np.floor(center_y - side / 2.0))
    right, bottom = left + side, top + side
    isolated = np.full_like(image, background)
    isolated[instance_mask] = image[instance_mask]
    canvas = np.full((side, side, 3), background, dtype=np.uint8)
    src_left, src_top = max(0, left), max(0, top)
    src_right, src_bottom = min(image.shape[1], right), min(image.shape[0], bottom)
    if src_right <= src_left or src_bottom <= src_top:
        return None
    dst_left, dst_top = src_left - left, src_top - top
    canvas[dst_top:dst_top + src_bottom - src_top, dst_left:dst_left + src_right - src_left] = (
        isolated[src_top:src_bottom, src_left:src_right]
    )
    return cv2.resize(canvas, (output_size, output_size), interpolation=cv2.INTER_AREA)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pose-dataset", default="data/demo_monocular_pose_v1/yolo_pose")
    parser.add_argument("--raw", default="data/demo_monocular_pose_v1/raw")
    parser.add_argument("--output", default="data/demo_rotation_v1")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--padding", type=float, default=1.30)
    parser.add_argument("--from-raw-split", action="store_true")
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if args.size < 64 or args.padding < 1.0:
        raise SystemExit("--size must be >=64 and --padding must be >=1.0")
    pose_dataset = root_path(args.pose_dataset)
    raw = root_path(args.raw)
    output = root_path(args.output)
    if args.clean and output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    stats = {"images": {}, "instances": {}, "classes": {}}
    if args.from_raw_split:
        stems = [path.stem for path in sorted((raw / "meta").glob("*.json"))]
        rng = random.Random(args.seed)
        rng.shuffle(stems)
        val_count = max(1, round(len(stems) * args.val_ratio))
        split_stems = {"val": stems[:val_count], "train": stems[val_count:]}
    else:
        split_stems = {
            split: [path.stem for path in sorted((pose_dataset / "images" / split).glob("*"))]
            for split in ("train", "val")
        }

    for split in ("train", "val"):
        records = []
        class_counts: Counter[int] = Counter()
        stems = split_stems[split]
        crop_dir = output / "images" / split
        crop_dir.mkdir(parents=True, exist_ok=True)
        for stem in stems:
            meta_path = raw / "meta" / f"{stem}.json"
            mask_path = raw / "masks" / f"{stem}.png"
            source_path = raw / "images" / f"{stem}.png"
            if not meta_path.is_file() or not mask_path.is_file() or not source_path.is_file():
                continue
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            source = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if source is None or mask is None:
                continue
            for instance in metadata["instances"]:
                mask_id = int(instance["mask_id"])
                crop = square_instance_crop(source, mask == mask_id, args.size, args.padding)
                if crop is None:
                    continue
                class_id = int(instance["class_id"])
                filename = f"{stem}_mask{mask_id}.png"
                cv2.imwrite(str(crop_dir / filename), crop)
                records.append(
                    {
                        "image": f"images/{split}/{filename}",
                        "source_stem": stem,
                        "mask_id": mask_id,
                        "class_id": class_id,
                        "rotation_matrix_model_to_camera": instance["pose"]["rotation_matrix"],
                        "translation_m": instance["pose"]["translation_m"],
                    }
                )
                class_counts[class_id] += 1
        manifest = output / f"{split}.jsonl"
        manifest.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        stats["images"][split] = len(stems)
        stats["instances"][split] = len(records)
        stats["classes"][split] = {str(key): value for key, value in sorted(class_counts.items())}
    stats.update({"crop_size": args.size, "padding": args.padding, "seed": args.seed,
                  "from_raw_split": args.from_raw_split, "val_ratio": args.val_ratio})
    (output / "dataset_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), **stats}, indent=2))


if __name__ == "__main__":
    main()
