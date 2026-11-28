"""Validate the CPU CAD silhouette renderer against synthetic ground-truth masks."""
from __future__ import annotations

import argparse
import heapq
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from monocular_geometry import ROOT, camera_matrix, load_pose_catalog
from silhouette_geometry import load_metric_mesh, mask_overlap_metrics, render_mesh_silhouette


def root_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "p10": None, "min": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "p10": float(np.percentile(array, 10)),
        "min": float(np.min(array)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="data/demo_monocular_pose_v1/yolo_pose/images/val")
    parser.add_argument("--raw", default="data/demo_monocular_pose_v1/raw")
    parser.add_argument("--output", default="final_results/silhouette_renderer_evaluation.json")
    parser.add_argument("--failure-dir", default="final_results/silhouette_renderer_failures")
    parser.add_argument("--save-worst", type=int, default=12)
    parser.add_argument("--max-images", type=int, default=0)
    args = parser.parse_args()

    images_dir = root_path(args.images)
    raw = root_path(args.raw)
    image_paths = sorted(path for path in images_dir.glob("*") if path.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if args.max_images:
        image_paths = image_paths[:args.max_images]
    if not image_paths:
        raise SystemExit(f"No images found under {images_dir}")
    catalog = load_pose_catalog()
    meshes = {class_id: load_metric_mesh(model) for class_id, model in catalog.items()}
    all_ious: list[float] = []
    all_truth_recalls: list[float] = []
    all_rendered_precisions: list[float] = []
    per_class: dict[int, list[float]] = defaultdict(list)
    worst: list[tuple[float, str, int, int]] = []
    images_evaluated = 0

    for image_path in image_paths:
        metadata_path = raw / "meta" / f"{image_path.stem}.json"
        mask_path = raw / "masks" / f"{image_path.stem}.png"
        if not metadata_path.is_file() or not mask_path.is_file():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        instance_mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if instance_mask is None:
            continue
        height, width = instance_mask.shape[:2]
        intrinsics = camera_matrix(metadata["camera"])
        for instance in metadata["instances"]:
            class_id = int(instance["class_id"])
            truth = instance_mask == int(instance["mask_id"])
            transform = np.asarray(instance["pose"]["transform_model_m_to_camera_m"], dtype=np.float64)
            vertices, faces = meshes[class_id]
            rendered = render_mesh_silhouette(vertices, faces, transform, intrinsics, height, width)
            overlap = mask_overlap_metrics(truth, rendered)
            iou = overlap["iou"]
            all_ious.append(iou)
            all_truth_recalls.append(overlap["visible_truth_recall"])
            all_rendered_precisions.append(overlap["rendered_precision"])
            per_class[class_id].append(iou)
            item = (iou, image_path.stem, int(instance["mask_id"]), class_id)
            if args.save_worst > 0:
                if len(worst) < args.save_worst:
                    heapq.heappush(worst, (-iou, *item[1:]))
                elif iou < -worst[0][0]:
                    heapq.heapreplace(worst, (-iou, *item[1:]))
        images_evaluated += 1

    report = {
        "images_evaluated": images_evaluated,
        "instances_evaluated": len(all_ious),
        "silhouette_iou": stats(all_ious),
        "visible_truth_recall": stats(all_truth_recalls),
        "rendered_precision": stats(all_rendered_precisions),
        "per_class": {
            str(class_id): {"name": catalog[class_id]["name"], "count": len(values), "silhouette_iou": stats(values)}
            for class_id, values in sorted(per_class.items())
        },
        "interpretation": "This is an oracle-pose renderer consistency test, not a pose-estimation result.",
    }
    output = root_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    failure_dir = root_path(args.failure_dir)
    failure_dir.mkdir(parents=True, exist_ok=True)
    for negative_iou, stem, mask_id, class_id in sorted(worst, reverse=True):
        metadata = json.loads((raw / "meta" / f"{stem}.json").read_text(encoding="utf-8"))
        source = cv2.imread(str(raw / "images" / f"{stem}.png"), cv2.IMREAD_COLOR)
        instance_mask = cv2.imread(str(raw / "masks" / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        if source is None or instance_mask is None:
            continue
        instance = next(item for item in metadata["instances"] if int(item["mask_id"]) == mask_id)
        transform = np.asarray(instance["pose"]["transform_model_m_to_camera_m"], dtype=np.float64)
        vertices, faces = meshes[class_id]
        rendered = render_mesh_silhouette(
            vertices, faces, transform, camera_matrix(metadata["camera"]), source.shape[0], source.shape[1]
        ).astype(bool)
        truth = instance_mask == mask_id
        canvas = (source.astype(np.float32) * 0.45).astype(np.uint8)
        canvas[truth & ~rendered] = (40, 220, 40)
        canvas[rendered & ~truth] = (40, 40, 230)
        canvas[truth & rendered] = (80, 230, 230)
        cv2.putText(canvas, f"{catalog[class_id]['name']} IoU={-negative_iou:.3f}", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(failure_dir / f"{stem}_mask{mask_id}.jpg"), canvas)
    print(json.dumps({"output": str(output), "images_evaluated": images_evaluated,
                      "instances_evaluated": len(all_ious), "silhouette_iou": report["silhouette_iou"]}, indent=2))


if __name__ == "__main__":
    main()
