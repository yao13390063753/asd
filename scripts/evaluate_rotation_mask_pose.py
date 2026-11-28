"""Evaluate rotation regression plus mask/CAD metric translation with oracle class and mask."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from monocular_geometry import ROOT, camera_matrix, load_pose_catalog
from silhouette_geometry import (
    estimate_translation_from_mask,
    load_metric_mesh,
    mask_overlap_metrics,
    render_mesh_silhouette,
)
from train_rotation_regressor import (
    ClassConditionedRotationRegressor,
    RotationCropDataset,
    load_symmetries,
    resolve_device,
    rotation_6d_to_matrix,
    symmetry_angles,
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
    parser.add_argument("--checkpoint", default="final_results/rotation_regressor_best.pt")
    parser.add_argument("--data", default="data/demo_rotation_v1")
    parser.add_argument("--raw", default="data/demo_monocular_pose_v1/raw")
    parser.add_argument("--split", default="val")
    parser.add_argument("--symmetries", default="configs/symmetry_candidates.yaml")
    parser.add_argument("--output", default="final_results/rotation_mask_pose_evaluation.json")
    parser.add_argument("--visible-threshold", type=float, default=0.80)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = resolve_device(args.device)
    checkpoint = torch.load(root_path(args.checkpoint), map_location=device, weights_only=False)
    classes = int(checkpoint["classes"])
    model = ClassConditionedRotationRegressor(classes, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    dataset = RotationCropDataset(root_path(args.data), args.split, training=False)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                        pin_memory=device.type == "cuda")
    symmetries = load_symmetries(root_path(args.symmetries), classes, device)
    catalog = load_pose_catalog()
    meshes = {class_id: load_metric_mesh(model_item) for class_id, model_item in catalog.items()}
    raw = root_path(args.raw)
    rotation_errors: list[float] = []
    translation_errors: list[float] = []
    low_occlusion_translation_errors: list[float] = []
    per_class_rotation: dict[int, list[float]] = defaultdict(list)
    per_class_translation: dict[int, list[float]] = defaultdict(list)
    pose_2mm_10deg = 0
    pose_5mm_20deg = 0
    failures = 0
    record_offset = 0

    with torch.no_grad():
        for images, class_ids, truth_rotations in loader:
            images = images.to(device)
            class_ids_device = class_ids.to(device)
            truth_device = truth_rotations.to(device)
            predicted = rotation_6d_to_matrix(model(images, class_ids_device))
            _, aware = symmetry_angles(predicted, truth_device, class_ids_device, symmetries)
            predicted_np = predicted.cpu().numpy()
            batch_records = dataset.records[record_offset:record_offset + len(class_ids)]
            record_offset += len(class_ids)
            for record, class_id_tensor, predicted_rotation, rotation_error in zip(
                batch_records, class_ids, predicted_np, aware
            ):
                class_id = int(class_id_tensor)
                stem, mask_id = record["source_stem"], int(record["mask_id"])
                meta_path, mask_path = raw / "meta" / f"{stem}.json", raw / "masks" / f"{stem}.png"
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                instance_mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
                if instance_mask is None:
                    failures += 1
                    continue
                observed = instance_mask == mask_id
                intrinsics = camera_matrix(metadata["camera"])
                vertices, faces = meshes[class_id]
                try:
                    translation, _ = estimate_translation_from_mask(vertices, predicted_rotation, intrinsics, observed)
                except ValueError:
                    failures += 1
                    continue
                truth_translation = np.asarray(record["translation_m"], dtype=np.float64)
                translation_error = float(np.linalg.norm(translation - truth_translation) * 1000.0)
                truth_transform = np.eye(4, dtype=np.float64)
                truth_transform[:3, :3] = np.asarray(record["rotation_matrix_model_to_camera"], dtype=np.float64)
                truth_transform[:3, 3] = truth_translation
                rendered = render_mesh_silhouette(
                    vertices, faces, truth_transform, intrinsics, instance_mask.shape[0], instance_mask.shape[1]
                )
                visibility = mask_overlap_metrics(observed, rendered)["rendered_precision"]
                rotation_errors.append(float(rotation_error))
                translation_errors.append(translation_error)
                per_class_rotation[class_id].append(float(rotation_error))
                per_class_translation[class_id].append(translation_error)
                if visibility >= args.visible_threshold:
                    low_occlusion_translation_errors.append(translation_error)
                if translation_error <= 2.0 and rotation_error <= 10.0:
                    pose_2mm_10deg += 1
                if translation_error <= 5.0 and rotation_error <= 20.0:
                    pose_5mm_20deg += 1

    count = len(rotation_errors)
    report = {
        "checkpoint": str(root_path(args.checkpoint)),
        "dataset": str(root_path(args.data)),
        "raw": str(raw),
        "oracle_inputs": ["class_id", "instance_mask", "camera_intrinsics"],
        "instances": count,
        "failures": failures,
        "rotation_error_deg_symmetry_candidate_aware": summary(rotation_errors),
        "translation_error_mm": summary(translation_errors),
        "translation_error_mm_low_occlusion": summary(low_occlusion_translation_errors),
        "pose_within_2mm_10deg": pose_2mm_10deg / count if count else 0.0,
        "pose_within_5mm_20deg": pose_5mm_20deg / count if count else 0.0,
        "per_class": {
            str(class_id): {
                "name": catalog[class_id]["name"],
                "count": len(per_class_rotation[class_id]),
                "rotation_error_deg": summary(per_class_rotation[class_id]),
                "translation_error_mm": summary(per_class_translation[class_id]),
            }
            for class_id in sorted(per_class_rotation)
        },
        "interpretation": "Pose evaluation with oracle class/mask; detector and real-camera domain gap are excluded.",
    }
    output = root_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(output), "instances": count,
                      "rotation_error_deg": report["rotation_error_deg_symmetry_candidate_aware"],
                      "translation_error_mm": report["translation_error_mm"],
                      "pose_within_5mm_20deg": report["pose_within_5mm_20deg"]}, indent=2))


if __name__ == "__main__":
    main()
