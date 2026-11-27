"""Append targeted renderings to a copied training split while keeping the original val split."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import yaml

from build_dataset import polygon_lines

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/demo_v1/yolo")
    ap.add_argument("--raw", default="data/demo_v2/raw")
    ap.add_argument("--output", default="data/demo_v2/yolo_v2")
    args = ap.parse_args()
    base, raw, out = (ROOT / args.base).resolve(), (ROOT / args.raw).resolve(), (ROOT / args.output).resolve()
    if out.exists():
        raise SystemExit(f"Output exists, preserving it: {out}")
    shutil.copytree(base, out)
    (out / "data.yaml").write_text(yaml.safe_dump({"path": str(out), "train": "images/train", "val": "images/val",
                                                    "nc": 20, "names": yaml.safe_load((ROOT / "configs/demo_classes.yaml").read_text(encoding="utf-8"))["names"]},
                                                   sort_keys=False, allow_unicode=True), encoding="utf-8")
    counts_path = out / "counts.json"
    stats = json.loads(counts_path.read_text(encoding="utf-8"))
    added = 0
    for image in sorted((raw / "images").glob("*.png")):
        mask = cv2.imread(str(raw / "masks" / image.name), cv2.IMREAD_UNCHANGED)
        meta = json.loads((raw / "meta" / f"{image.stem}.json").read_text(encoding="utf-8"))
        labels = []
        for item in meta["instances"]:
            line = polygon_lines(mask == int(item["mask_id"]), int(item["class_id"]))
            if not line:
                stats["skipped_invisible_instances"][str(item["class_id"])] = stats["skipped_invisible_instances"].get(str(item["class_id"]), 0) + 1
                continue
            labels.extend(line)
            key = str(item["class_id"])
            stats["instances"]["train"][key] = stats["instances"]["train"].get(key, 0) + 1
        if not labels:
            stats["skipped_empty_images"] += 1
            continue
        supplement_stem = f"{raw.parent.name}_{image.stem}"
        dst_img, dst_lbl = out / "images/train" / f"{supplement_stem}{image.suffix}", out / "labels/train" / f"{supplement_stem}.txt"
        shutil.copy2(image, dst_img)
        dst_lbl.write_text("\n".join(labels) + "\n", encoding="utf-8")
        stats["images"]["train"] += 1
        stats["input_images"] += 1
        added += 1
    # Recompute split inventory from disk to catch filename collisions.
    for split in ("train", "val"):
        image_files = list((out / "images" / split).glob("*.png"))
        stats["images"][split] = len(image_files)
        per_class = {str(i): 0 for i in range(20)}
        for label in (out / "labels" / split).glob("*.txt"):
            for line in label.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    cid = line.split()[0]
                    per_class[cid] += 1
        stats["instances"][split] = per_class
    stats["input_images"] = stats["images"]["train"] + stats["images"]["val"]
    stats["supplement_source"] = str(raw.relative_to(ROOT))
    counts_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"supplement_images={added} total_train={stats['images']['train']} val={stats['images']['val']}")


if __name__ == "__main__":
    main()
