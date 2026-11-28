"""Evaluate a symmetry-aware rotation checkpoint on clean or occluded crop datasets."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from monocular_geometry import ROOT, load_pose_catalog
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


def angle_summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean_deg": None, "median_deg": None, "p90_deg": None, "within_10deg": None, "within_20deg": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean_deg": float(np.mean(array)),
        "median_deg": float(np.median(array)),
        "p90_deg": float(np.percentile(array, 90)),
        "within_10deg": float(np.mean(array <= 10.0)),
        "within_20deg": float(np.mean(array <= 20.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="final_results/rotation_regressor_best.pt")
    parser.add_argument("--data", default="data/demo_rotation_v1")
    parser.add_argument("--split", default="val")
    parser.add_argument("--symmetries", default="configs/symmetry_candidates.yaml")
    parser.add_argument("--output", default="final_results/rotation_regressor_evaluation.json")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = resolve_device(args.device)
    checkpoint = torch.load(root_path(args.checkpoint), map_location=device, weights_only=False)
    classes = int(checkpoint["classes"])
    model = ClassConditionedRotationRegressor(classes=classes, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    dataset = RotationCropDataset(root_path(args.data), args.split, training=False)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                        pin_memory=device.type == "cuda")
    symmetries = load_symmetries(root_path(args.symmetries), classes, device)
    raw_angles: list[float] = []
    aware_angles: list[float] = []
    per_class: dict[int, list[float]] = defaultdict(list)
    with torch.no_grad():
        for images, class_ids, truth in loader:
            images, class_ids, truth = images.to(device), class_ids.to(device), truth.to(device)
            predicted = rotation_6d_to_matrix(model(images, class_ids))
            raw, aware = symmetry_angles(predicted, truth, class_ids, symmetries)
            raw_angles.extend(raw)
            aware_angles.extend(aware)
            for class_id, angle in zip(class_ids.cpu().tolist(), aware):
                per_class[int(class_id)].append(float(angle))
    catalog = load_pose_catalog()
    report = {
        "checkpoint": str(root_path(args.checkpoint)),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "dataset": str(root_path(args.data)),
        "split": args.split,
        "instances": len(dataset),
        "raw_rotation_error": angle_summary(raw_angles),
        "symmetry_candidate_aware_rotation_error": angle_summary(aware_angles),
        "symmetry_status": checkpoint.get("symmetry_status"),
        "per_class": {
            str(class_id): {"name": catalog[class_id]["name"], "count": len(values), "rotation_error": angle_summary(values)}
            for class_id, values in sorted(per_class.items())
        },
    }
    output = root_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(output), "instances": len(dataset),
                      "raw_rotation_error": report["raw_rotation_error"],
                      "symmetry_candidate_aware_rotation_error": report["symmetry_candidate_aware_rotation_error"]}, indent=2))


if __name__ == "__main__":
    main()
