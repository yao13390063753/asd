"""Propose reviewable axis-aligned rotational symmetries from the 20 CAD meshes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
import yaml
from scipy.spatial import cKDTree

from monocular_geometry import ROOT, load_pose_catalog
from symmetry_geometry import (
    corner_permutation,
    homogeneous_symmetry,
    largest_contained_rotation_subgroup,
    proper_axis_rotations,
)


def root_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def mesh_path(model: dict) -> Path:
    path = Path(model["mesh"])
    return path if path.is_absolute() else ROOT / path


def symmetric_surface_distance(points: np.ndarray, transformed: np.ndarray, diagonal: float) -> dict[str, float]:
    original_tree = cKDTree(points)
    transformed_tree = cKDTree(transformed)
    forward = original_tree.query(transformed, workers=-1)[0]
    backward = transformed_tree.query(points, workers=-1)[0]
    distances = np.concatenate((forward, backward)) / max(diagonal, 1e-12)
    return {
        "mean_diagonal_fraction": float(np.mean(distances)),
        "median_diagonal_fraction": float(np.median(distances)),
        "p95_diagonal_fraction": float(np.percentile(distances, 95)),
        "max_diagonal_fraction": float(np.max(distances)),
    }


def analyze_model(model: dict, sample_count: int, seed: int,
                  median_threshold: float, p95_threshold: float) -> dict:
    mesh = trimesh.load_mesh(mesh_path(model), process=True)
    if not isinstance(mesh, trimesh.Trimesh):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    points, _ = trimesh.sample.sample_surface(mesh, sample_count, seed=seed + int(model["class_id"]))
    center = np.asarray(mesh.bounds, dtype=np.float64).mean(axis=0)
    diagonal = float(np.linalg.norm(mesh.extents))
    measurements = []
    raw_candidate_ids: set[int] = set()
    for rotation_id, rotation in enumerate(proper_axis_rotations()):
        transform = homogeneous_symmetry(rotation, center)
        transformed = (rotation @ points.T).T + transform[:3, 3]
        distance = symmetric_surface_distance(points, transformed, diagonal)
        is_identity = bool(np.allclose(rotation, np.eye(3)))
        is_candidate = is_identity or (
            distance["median_diagonal_fraction"] <= median_threshold
            and distance["p95_diagonal_fraction"] <= p95_threshold
        )
        if is_candidate:
            raw_candidate_ids.add(rotation_id)
        measurements.append(
            {
                "rotation_id": rotation_id,
                "identity": is_identity,
                "raw_threshold_pass": is_candidate,
                "rotation_matrix": rotation.astype(int).tolist(),
                "transform_model_to_equivalent_model": transform.tolist(),
                "box_corner_permutation": list(corner_permutation(rotation)),
                **distance,
            }
        )
    scores = {item["rotation_id"]: item["p95_diagonal_fraction"] for item in measurements}
    subgroup = largest_contained_rotation_subgroup(raw_candidate_ids, scores)
    candidates = [item for item in measurements if item["rotation_id"] in subgroup]
    return {
        "class_id": int(model["class_id"]),
        "name": model["name"],
        "mesh": model["mesh"],
        "sample_count": sample_count,
        "mesh_extents_model_unit": [float(value) for value in mesh.extents],
        "raw_threshold_candidate_count": len(raw_candidate_ids),
        "candidate_count": len(candidates),
        "selected_rotation_ids": sorted(subgroup),
        "status": "auto_candidates_need_human_review",
        "candidates": candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default="configs/pose_catalog.yaml")
    parser.add_argument("--output", default="configs/symmetry_candidates.yaml")
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--median-threshold", type=float, default=0.012)
    parser.add_argument("--p95-threshold", type=float, default=0.030)
    args = parser.parse_args()
    if args.samples < 1000:
        raise SystemExit("--samples must be at least 1000")
    catalog = load_pose_catalog(root_path(args.catalog))
    analyses = [
        analyze_model(model, args.samples, args.seed, args.median_threshold, args.p95_threshold)
        for _, model in sorted(catalog.items())
    ]
    report = {
        "schema_version": "1.0",
        "status": "auto_candidates_need_human_review",
        "method": "bidirectional_surface_chamfer_over_24_proper_axis_rotations",
        "thresholds": {
            "median_diagonal_fraction": args.median_threshold,
            "p95_diagonal_fraction": args.p95_threshold,
        },
        "notes": [
            "Candidates are not authoritative symmetry annotations.",
            "Only axis-aligned proper rotations are tested; continuous and oblique symmetries are out of scope.",
            "A model author must review candidates before runtime pose equivalence uses them.",
        ],
        "models": analyses,
    }
    output = root_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(report, sort_keys=False, allow_unicode=True), encoding="utf-8")
    summary = {item["name"]: item["candidate_count"] for item in analyses}
    print(json.dumps({"output": str(output), "candidate_counts": summary}, indent=2))


if __name__ == "__main__":
    main()
