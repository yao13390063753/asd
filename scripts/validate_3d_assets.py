"""Validate the CAD pose catalog and optional RGB-D/6D synthetic output."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]


def resolve_from_root(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def validate_catalog(path: Path) -> tuple[dict[int, dict], list[str]]:
    errors: list[str] = []
    if not path.is_file():
        return {}, [f"catalog not found: {path}"]
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    models = config.get("models", [])
    by_id: dict[int, dict] = {}
    names: set[str] = set()
    for index, item in enumerate(models):
        label = f"models[{index}]"
        try:
            class_id = int(item["class_id"])
            name = str(item["name"])
            mesh = resolve_from_root(str(item["mesh"]))
            scale = float(item["mesh_unit_to_meter"])
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"{label}: invalid required field: {exc}")
            continue
        if class_id in by_id:
            errors.append(f"{label}: duplicate class_id {class_id}")
        if name in names:
            errors.append(f"{label}: duplicate name {name}")
        if not mesh.is_file():
            errors.append(f"{label}: mesh not found: {mesh}")
        if scale <= 0:
            errors.append(f"{label}: mesh_unit_to_meter must be positive")
        if not isinstance(item.get("connectors", []), list):
            errors.append(f"{label}: connectors must be a list")
        by_id[class_id] = item
        names.add(name)
    expected_ids = set(range(20))
    if set(by_id) != expected_ids:
        errors.append(
            f"catalog class IDs must be 0..19; missing={sorted(expected_ids - set(by_id))} "
            f"extra={sorted(set(by_id) - expected_ids)}"
        )
    return by_id, errors


def check_rotation(rotation: np.ndarray, label: str, errors: list[str]) -> None:
    if rotation.shape != (3, 3):
        errors.append(f"{label}: rotation_matrix must be 3x3")
        return
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4):
        errors.append(f"{label}: rotation_matrix is not orthonormal")
    determinant = float(np.linalg.det(rotation))
    if not np.isclose(determinant, 1.0, atol=1e-4):
        errors.append(f"{label}: rotation determinant is {determinant:.6f}, expected 1")


def validate_dataset(dataset: Path, catalog: dict[int, dict]) -> tuple[dict, list[str]]:
    errors: list[str] = []
    meta_files = sorted((dataset / "meta").glob("*.json"))
    stats = {"samples": len(meta_files), "instances": 0, "classes": {}}
    if not meta_files:
        return stats, [f"no metadata files found under {dataset / 'meta'}"]
    for meta_path in meta_files:
        stem = meta_path.stem
        image_path = dataset / "images" / f"{stem}.png"
        mask_path = dataset / "masks" / f"{stem}.png"
        depth_path = dataset / "depth" / f"{stem}.png"
        label = meta_path.relative_to(dataset).as_posix()
        for required in (image_path, mask_path, depth_path):
            if not required.is_file():
                errors.append(f"{label}: missing {required.relative_to(dataset).as_posix()}")
        if any(not path.is_file() for path in (image_path, mask_path, depth_path)):
            continue
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if image is None or mask is None or depth is None:
            errors.append(f"{label}: OpenCV could not read image/mask/depth")
            continue
        if image.shape[:2] != mask.shape[:2] or mask.shape != depth.shape:
            errors.append(
                f"{label}: shape mismatch image={image.shape[:2]} mask={mask.shape} depth={depth.shape}"
            )
        if depth.dtype != np.uint16:
            errors.append(f"{label}: depth dtype is {depth.dtype}, expected uint16")
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        camera = metadata.get("camera", {})
        for key in ("fx", "fy", "cx", "cy", "scene_unit_to_meter"):
            value = camera.get(key)
            if not isinstance(value, (int, float)) or not np.isfinite(value):
                errors.append(f"{label}: camera.{key} is missing or non-finite")
        if float(camera.get("fx", 0)) <= 0 or float(camera.get("fy", 0)) <= 0:
            errors.append(f"{label}: camera focal length must be positive")
        for index, item in enumerate(metadata.get("instances", [])):
            instance_label = f"{label}:instances[{index}]"
            class_id = int(item.get("class_id", -1))
            mask_id = int(item.get("mask_id", 0))
            if class_id not in catalog:
                errors.append(f"{instance_label}: unknown class_id {class_id}")
            if not np.any(mask == mask_id):
                errors.append(f"{instance_label}: mask_id {mask_id} has no visible pixels")
            pose = item.get("pose", {})
            transform = np.asarray(pose.get("transform_model_m_to_camera_m", []), dtype=float)
            rotation = np.asarray(pose.get("rotation_matrix", []), dtype=float)
            translation = np.asarray(pose.get("translation_m", []), dtype=float)
            if transform.shape != (4, 4):
                errors.append(f"{instance_label}: transform must be 4x4")
            else:
                if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-7):
                    errors.append(f"{instance_label}: transform last row is invalid")
                if translation.shape == (3,) and not np.allclose(transform[:3, 3], translation, atol=1e-7):
                    errors.append(f"{instance_label}: translation does not match transform")
                if rotation.shape == (3, 3) and not np.allclose(transform[:3, :3], rotation, atol=1e-7):
                    errors.append(f"{instance_label}: rotation does not match transform")
            check_rotation(rotation, instance_label, errors)
            stats["instances"] += 1
            stats["classes"][str(class_id)] = stats["classes"].get(str(class_id), 0) + 1
        foreground = mask > 0
        if np.any(foreground) and not np.any(depth[foreground] > 0):
            errors.append(f"{label}: foreground has no valid depth")
    return stats, errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default="configs/pose_catalog.yaml")
    parser.add_argument("--dataset", default=None, help="optional generated raw RGB-D dataset directory")
    args = parser.parse_args()
    catalog_path = resolve_from_root(args.catalog)
    catalog, errors = validate_catalog(catalog_path)
    report: dict = {
        "catalog": str(catalog_path),
        "catalog_models": len(catalog),
    }
    if args.dataset:
        dataset_path = resolve_from_root(args.dataset)
        stats, dataset_errors = validate_dataset(dataset_path, catalog)
        report["dataset"] = str(dataset_path)
        report["dataset_stats"] = stats
        errors.extend(dataset_errors)
    report["errors"] = errors
    report["ok"] = not errors
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
