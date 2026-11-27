"""Convert instance-ID masks into YOLO segmentation polygons and a seeded split."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def polygon_lines(mask: np.ndarray, class_id: int) -> list[str]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 8:
        return []
    perimeter = cv2.arcLength(contour, True)
    contour = cv2.approxPolyDP(contour, max(0.75, perimeter * 0.0015), True).reshape(-1, 2)
    if len(contour) < 3:
        return []
    h, w = mask.shape
    coords = []
    for x, y in contour:
        coords.extend((f"{np.clip(x / w, 0, 1):.6f}", f"{np.clip(y / h, 0, 1):.6f}"))
    return [str(class_id) + " " + " ".join(coords)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--clean", action="store_true", help="replace only generated demo_v1/yolo outputs")
    args = ap.parse_args()
    raw = ROOT / "data/demo_v1/raw"
    out = ROOT / "data/demo_v1/yolo"
    cfg = yaml.safe_load((ROOT / "configs/demo_classes.yaml").read_text(encoding="utf-8"))
    if args.clean and out.exists():
        shutil.rmtree(out)
    samples = sorted((raw / "images").glob("*.png"))
    if not samples:
        raise SystemExit(f"No rendered images under {raw / 'images'}")
    rng = random.Random(args.seed)
    ids = list(range(len(samples)))
    rng.shuffle(ids)
    val_ids = set(ids[: max(1, round(len(ids) * args.val_ratio))])
    counts = {"train": {i: 0 for i in range(cfg["nc"])}, "val": {i: 0 for i in range(cfg["nc"])} }
    image_counts = {"train": 0, "val": 0}
    skipped_instances = {i: 0 for i in range(cfg["nc"])}
    skipped_empty_images = 0
    for idx, image_path in enumerate(samples):
        split = "val" if idx in val_ids else "train"
        mask_path = raw / "masks" / image_path.name
        meta_path = raw / "meta" / f"{image_path.stem}.json"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None or mask.ndim != 2:
            raise ValueError(f"Missing or invalid mask: {mask_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        lines = []
        for item in meta["instances"]:
            instance = mask == int(item["mask_id"])
            part = polygon_lines(instance, int(item["class_id"]))
            if not part:
                skipped_instances[int(item["class_id"])] += 1
                continue
            lines.extend(part)
            counts[split][int(item["class_id"])] += 1
        if not lines:
            skipped_empty_images += 1
            continue
        image_out = out / "images" / split / image_path.name
        label_out = out / "labels" / split / f"{image_path.stem}.txt"
        image_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, image_out)
        label_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        image_counts[split] += 1
    data_yaml = {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
                 "nc": cfg["nc"], "names": cfg["names"]}
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")
    stats = {"instances": counts, "images": image_counts, "skipped_invisible_instances": skipped_instances,
             "skipped_empty_images": skipped_empty_images, "input_images": len(samples),
             "split_seed": args.seed, "val_ratio_requested": args.val_ratio}
    (out / "counts.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"input_images={len(samples)} train={image_counts['train']} val={image_counts['val']} skipped_empty={skipped_empty_images}")
    print(f"skipped_invisible_instances={sum(skipped_instances.values())}")
    print(f"dataset={out / 'data.yaml'}")


if __name__ == "__main__":
    main()
