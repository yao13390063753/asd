"""Measure metric translation recoverability from a mask when rotation is known."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from monocular_geometry import ROOT, camera_matrix, load_pose_catalog
from silhouette_geometry import (
    estimate_translation_from_mask,
    load_metric_mesh,
    mask_overlap_metrics,
    render_mesh_silhouette,
)


def root_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "p90": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
        "max": float(np.max(array)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="data/demo_monocular_pose_v1/yolo_pose/images/val")
    parser.add_argument("--raw", default="data/demo_monocular_pose_v1/raw")
    parser.add_argument("--output", default="final_results/translation_from_mask_oracle_rotation.json")
    parser.add_argument("--visible-threshold", type=float, default=0.80)
    parser.add_argument("--max-images", type=int, default=0)
    args = parser.parse_args()
    images_dir, raw = root_path(args.images), root_path(args.raw)
    image_paths = sorted(path for path in images_dir.glob("*") if path.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if args.max_images:
        image_paths = image_paths[:args.max_images]
    catalog = load_pose_catalog()
    meshes = {class_id: load_metric_mesh(model) for class_id, model in catalog.items()}
    all_errors: list[float] = []
    visible_errors: list[float] = []
    bbox_fit_rmse: list[float] = []
    per_class: dict[int, list[float]] = defaultdict(list)
    failures = 0
    for image_path in image_paths:
        meta_path, mask_path = raw / "meta" / f"{image_path.stem}.json", raw / "masks" / f"{image_path.stem}.png"
        if not meta_path.is_file() or not mask_path.is_file():
            continue
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        instance_mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if instance_mask is None:
            continue
        intrinsics = camera_matrix(metadata["camera"])
        height, width = instance_mask.shape[:2]
        for instance in metadata["instances"]:
            class_id, mask_id = int(instance["class_id"]), int(instance["mask_id"])
            truth_mask = instance_mask == mask_id
            transform = np.asarray(instance["pose"]["transform_model_m_to_camera_m"], dtype=np.float64)
            vertices, faces = meshes[class_id]
            try:
                translation, fit_rmse = estimate_translation_from_mask(vertices, transform[:3, :3], intrinsics, truth_mask)
            except ValueError:
                failures += 1
                continue
            error_mm = float(np.linalg.norm(translation - transform[:3, 3]) * 1000.0)
            rendered = render_mesh_silhouette(vertices, faces, transform, intrinsics, height, width)
            visibility = mask_overlap_metrics(truth_mask, rendered)["rendered_precision"]
            all_errors.append(error_mm)
            bbox_fit_rmse.append(fit_rmse)
            per_class[class_id].append(error_mm)
            if visibility >= args.visible_threshold:
                visible_errors.append(error_mm)
    report = {
        "instances": len(all_errors),
        "failures": failures,
        "visible_threshold": args.visible_threshold,
        "translation_error_mm_all": summary(all_errors),
        "translation_error_mm_low_occlusion": summary(visible_errors),
        "low_occlusion_instances": len(visible_errors),
        "normalized_bbox_fit_rmse": summary(bbox_fit_rmse),
        "per_class": {
            str(class_id): {"name": catalog[class_id]["name"], "count": len(values), "translation_error_mm": summary(values)}
            for class_id, values in sorted(per_class.items())
        },
        "interpretation": "Oracle-rotation diagnostic: measures mask-box translation recovery, not end-to-end pose accuracy.",
    }
    output = root_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(output), "instances": len(all_errors),
                      "translation_error_mm_all": report["translation_error_mm_all"],
                      "translation_error_mm_low_occlusion": report["translation_error_mm_low_occlusion"]}, indent=2))


if __name__ == "__main__":
    main()
