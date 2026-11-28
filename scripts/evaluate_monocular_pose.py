"""Evaluate YOLO keypoints plus PnP against synthetic metric 6D ground truth."""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".codex/ultralytics"))

import cv2
import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from monocular_geometry import camera_matrix, load_pose_catalog, model_box_keypoints, project_points, solve_pnp_pose


def root_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def mask_bbox_xyxy(mask: np.ndarray, mask_id: int) -> np.ndarray | None:
    ys, xs = np.nonzero(mask == mask_id)
    if not len(xs):
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float64)


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    left_top = np.maximum(a[:2], b[:2])
    right_bottom = np.minimum(a[2:], b[2:])
    intersection = float(np.prod(np.maximum(0.0, right_bottom - left_top)))
    area_a = float(np.prod(np.maximum(0.0, a[2:] - a[:2])))
    area_b = float(np.prod(np.maximum(0.0, b[2:] - b[:2])))
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def rotation_error_degrees(estimated: np.ndarray, truth: np.ndarray) -> float:
    relative = estimated @ truth.T
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def load_symmetry_candidates(path: Path, class_ids: set[int]) -> dict[int, list[dict]]:
    identity = {
        "rotation_id": 0,
        "identity": True,
        "rotation_matrix": np.eye(3, dtype=np.float64),
        "box_corner_permutation": np.arange(8, dtype=int),
    }
    result = {class_id: [identity] for class_id in class_ids}
    if not path.is_file():
        return result
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    for model in config.get("models", []):
        class_id = int(model["class_id"])
        parsed = []
        for candidate in model.get("candidates", []):
            parsed.append(
                {
                    **candidate,
                    "rotation_matrix": np.asarray(candidate["rotation_matrix"], dtype=np.float64),
                    "box_corner_permutation": np.asarray(candidate["box_corner_permutation"], dtype=int),
                }
            )
        if parsed:
            result[class_id] = parsed
    return result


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


def greedy_matches(ground_truth: list[dict], predictions: list[dict], minimum_iou: float) -> list[tuple[int, int, float]]:
    candidates: list[tuple[float, int, int]] = []
    for gt_id, gt in enumerate(ground_truth):
        for pred_id, pred in enumerate(predictions):
            if gt["class_id"] != pred["class_id"]:
                continue
            iou = box_iou(gt["bbox"], pred["bbox"])
            if iou >= minimum_iou:
                candidates.append((iou, gt_id, pred_id))
    matches: list[tuple[int, int, float]] = []
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    for iou, gt_id, pred_id in sorted(candidates, reverse=True):
        if gt_id in used_gt or pred_id in used_pred:
            continue
        used_gt.add(gt_id)
        used_pred.add(pred_id)
        matches.append((gt_id, pred_id, iou))
    return matches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="final_results/monocular_pose_best.pt")
    parser.add_argument("--images", default="data/demo_monocular_pose_v1/yolo_pose/images/val")
    parser.add_argument("--raw", default="data/demo_monocular_pose_v1/raw")
    parser.add_argument("--output", default="final_results/monocular_pose_evaluation.json")
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--nms-iou", type=float, default=0.70)
    parser.add_argument("--match-iou", type=float, default=0.25)
    parser.add_argument("--keypoint-conf", type=float, default=0.10)
    parser.add_argument("--max-reprojection-error", type=float, default=12.0)
    parser.add_argument("--pnp-method", choices=("epnp", "sqpnp"), default="sqpnp")
    parser.add_argument("--symmetry-candidates", default="configs/symmetry_candidates.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-images", type=int, default=0)
    args = parser.parse_args()

    weights = root_path(args.weights)
    images_dir = root_path(args.images)
    raw = root_path(args.raw)
    output = root_path(args.output)
    if not weights.is_file():
        raise SystemExit(f"Weights not found: {weights}")
    image_paths = sorted(path for path in images_dir.glob("*") if path.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if args.max_images:
        image_paths = image_paths[:args.max_images]
    if not image_paths:
        raise SystemExit(f"No validation images found under {images_dir}")

    catalog = load_pose_catalog()
    symmetry_candidates = load_symmetry_candidates(root_path(args.symmetry_candidates), set(catalog))
    object_points = {class_id: model_box_keypoints(item) for class_id, item in catalog.items()}
    model = YOLO(str(weights))
    pnp_flag = cv2.SOLVEPNP_SQPNP if args.pnp_method == "sqpnp" else cv2.SOLVEPNP_EPNP
    totals = defaultdict(int)
    translation_errors_mm: list[float] = []
    rotation_errors_deg: list[float] = []
    symmetry_aware_rotation_errors_deg: list[float] = []
    reprojection_errors_px: list[float] = []
    keypoint_errors_px: list[float] = []
    keypoint_errors_bbox_fraction: list[float] = []
    set_matched_keypoint_errors_px: list[float] = []
    set_matched_keypoint_errors_bbox_fraction: list[float] = []
    per_class: dict[int, dict[str, object]] = defaultdict(
        lambda: {"ground_truth": 0, "matched": 0, "pnp_success": 0, "translation_error_mm": [], "rotation_error_deg": []}
    )
    failures: list[dict] = []

    for image_path in image_paths:
        metadata_path = raw / "meta" / f"{image_path.stem}.json"
        mask_path = raw / "masks" / f"{image_path.stem}.png"
        if not metadata_path.is_file() or not mask_path.is_file():
            totals["missing_ground_truth_images"] += 1
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            totals["missing_ground_truth_images"] += 1
            continue
        intrinsics = camera_matrix(metadata["camera"])
        image_height, image_width = mask.shape[:2]
        truth: list[dict] = []
        for instance in metadata["instances"]:
            bbox = mask_bbox_xyxy(mask, int(instance["mask_id"]))
            if bbox is None:
                continue
            class_id = int(instance["class_id"])
            transform = np.asarray(instance["pose"]["transform_model_m_to_camera_m"], dtype=np.float64)
            projected, depth = project_points(object_points[class_id], transform, intrinsics)
            visible_keypoints = (
                (depth > 0)
                & np.isfinite(projected[:, 0])
                & np.isfinite(projected[:, 1])
                & (projected[:, 0] >= 0)
                & (projected[:, 0] < image_width)
                & (projected[:, 1] >= 0)
                & (projected[:, 1] < image_height)
            )
            truth.append(
                {
                    "class_id": class_id,
                    "bbox": bbox,
                    "transform": transform,
                    "keypoints": projected,
                    "visible_keypoints": visible_keypoints,
                }
            )
            per_class[class_id]["ground_truth"] += 1

        result = model.predict(
            str(image_path), conf=args.conf, iou=args.nms_iou, imgsz=args.imgsz,
            device=args.device, verbose=False,
        )[0]
        predictions: list[dict] = []
        if result.boxes is not None and result.keypoints is not None:
            boxes = result.boxes.xyxy.detach().cpu().numpy()
            classes = result.boxes.cls.detach().cpu().numpy().astype(int)
            scores = result.boxes.conf.detach().cpu().numpy()
            keypoints = result.keypoints.xy.detach().cpu().numpy()
            keypoint_conf = result.keypoints.conf
            kp_scores = (
                np.ones(keypoints.shape[:2], dtype=np.float32)
                if keypoint_conf is None else keypoint_conf.detach().cpu().numpy()
            )
            predictions = [
                {"class_id": int(cls), "bbox": box, "confidence": float(score), "keypoints": kp, "keypoint_scores": kp_score}
                for box, cls, score, kp, kp_score in zip(boxes, classes, scores, keypoints, kp_scores)
            ]

        matches = greedy_matches(truth, predictions, args.match_iou)
        totals["images_evaluated"] += 1
        totals["ground_truth_instances"] += len(truth)
        totals["predictions"] += len(predictions)
        totals["matched_instances"] += len(matches)
        for gt_id, pred_id, match_iou in matches:
            gt = truth[gt_id]
            pred = predictions[pred_id]
            class_id = gt["class_id"]
            per_class[class_id]["matched"] += 1
            valid = (
                (pred["keypoint_scores"] >= args.keypoint_conf)
                & np.isfinite(pred["keypoints"][:, 0])
                & np.isfinite(pred["keypoints"][:, 1])
            )
            comparable = valid & gt["visible_keypoints"]
            if np.any(comparable):
                errors_px = np.linalg.norm(pred["keypoints"][comparable] - gt["keypoints"][comparable], axis=1)
                keypoint_errors_px.extend(float(value) for value in errors_px)
                bbox_size = np.maximum(gt["bbox"][2:] - gt["bbox"][:2], 1.0)
                bbox_diagonal = float(np.linalg.norm(bbox_size))
                keypoint_errors_bbox_fraction.extend(float(value / bbox_diagonal) for value in errors_px)
            predicted_set = pred["keypoints"][valid]
            truth_set = gt["keypoints"][gt["visible_keypoints"]]
            if len(predicted_set) and len(truth_set):
                distances = np.linalg.norm(predicted_set[:, None, :] - truth_set[None, :, :], axis=2)
                predicted_ids, truth_ids = linear_sum_assignment(distances)
                set_errors_px = distances[predicted_ids, truth_ids]
                set_matched_keypoint_errors_px.extend(float(value) for value in set_errors_px)
                bbox_size = np.maximum(gt["bbox"][2:] - gt["bbox"][:2], 1.0)
                bbox_diagonal = float(np.linalg.norm(bbox_size))
                set_matched_keypoint_errors_bbox_fraction.extend(float(value / bbox_diagonal) for value in set_errors_px)
            if int(valid.sum()) < 4:
                totals["pnp_too_few_keypoints"] += 1
                failures.append({"image": image_path.name, "class_id": class_id, "reason": "fewer_than_4_keypoints"})
                continue
            solutions = []
            last_error: ValueError | None = None
            for symmetry in symmetry_candidates[class_id]:
                permutation = symmetry["box_corner_permutation"]
                try:
                    estimate, inliers, rmse = solve_pnp_pose(
                        object_points[class_id][permutation[valid]], pred["keypoints"][valid], intrinsics,
                        reprojection_error_px=args.max_reprojection_error,
                        flags=pnp_flag,
                    )
                    solutions.append((rmse, estimate, inliers, symmetry))
                except ValueError as error:
                    last_error = error
            if not solutions:
                totals["pnp_failed"] += 1
                failures.append({"image": image_path.name, "class_id": class_id, "reason": str(last_error or "no symmetry candidate produced a pose")})
                continue
            reprojection_rmse, estimated, _, chosen_symmetry = min(solutions, key=lambda item: item[0])
            if not chosen_symmetry.get("identity", False):
                totals["pnp_nonidentity_symmetry_selected"] += 1
            gt_transform = gt["transform"]
            translation_mm = float(np.linalg.norm(estimated[:3, 3] - gt_transform[:3, 3]) * 1000.0)
            rotation_deg = rotation_error_degrees(estimated[:3, :3], gt_transform[:3, :3])
            symmetry_rotation_deg = min(
                rotation_error_degrees(
                    estimated[:3, :3],
                    gt_transform[:3, :3] @ symmetry["rotation_matrix"],
                )
                for symmetry in symmetry_candidates[class_id]
            )
            totals["pnp_success"] += 1
            per_class[class_id]["pnp_success"] += 1
            per_class[class_id]["translation_error_mm"].append(translation_mm)
            per_class[class_id]["rotation_error_deg"].append(rotation_deg)
            translation_errors_mm.append(translation_mm)
            rotation_errors_deg.append(rotation_deg)
            symmetry_aware_rotation_errors_deg.append(symmetry_rotation_deg)
            reprojection_errors_px.append(float(reprojection_rmse))
            if translation_mm <= 2.0 and symmetry_rotation_deg <= 5.0:
                totals["pose_within_2mm_5deg"] += 1
            if translation_mm <= 5.0 and symmetry_rotation_deg <= 10.0:
                totals["pose_within_5mm_10deg"] += 1

    success = totals["pnp_success"]
    report_per_class = {}
    for class_id, values in sorted(per_class.items()):
        report_per_class[str(class_id)] = {
            "name": catalog[class_id]["name"],
            "ground_truth": values["ground_truth"],
            "matched": values["matched"],
            "pnp_success": values["pnp_success"],
            "translation_error_mm": summary(values["translation_error_mm"]),
            "rotation_error_deg": summary(values["rotation_error_deg"]),
        }
    report = {
        "weights": str(weights),
        "images": str(images_dir),
        "settings": vars(args),
        "counts": dict(totals),
        "rates": {
            "detection_match_recall": totals["matched_instances"] / totals["ground_truth_instances"] if totals["ground_truth_instances"] else 0.0,
            "pnp_success_per_ground_truth": success / totals["ground_truth_instances"] if totals["ground_truth_instances"] else 0.0,
            "pnp_success_per_match": success / totals["matched_instances"] if totals["matched_instances"] else 0.0,
            "pose_within_2mm_5deg_per_pnp": totals["pose_within_2mm_5deg"] / success if success else 0.0,
            "pose_within_5mm_10deg_per_pnp": totals["pose_within_5mm_10deg"] / success if success else 0.0,
        },
        "translation_error_mm": summary(translation_errors_mm),
        "rotation_error_deg_raw": summary(rotation_errors_deg),
        "rotation_error_deg_symmetry_candidate_aware": summary(symmetry_aware_rotation_errors_deg),
        "reprojection_rmse_px": summary(reprojection_errors_px),
        "matched_keypoint_error_px": summary(keypoint_errors_px),
        "matched_keypoint_error_bbox_fraction": summary(keypoint_errors_bbox_fraction),
        "set_matched_keypoint_error_px": summary(set_matched_keypoint_errors_px),
        "set_matched_keypoint_error_bbox_fraction": summary(set_matched_keypoint_errors_bbox_fraction),
        "rotation_metric_note": "Raw rotation error does not yet quotient object symmetries and can over-penalize symmetric bricks.",
        "per_class": report_per_class,
        "failure_examples": failures[:100],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(output), "counts": report["counts"], "rates": report["rates"], "matched_keypoint_error_px": report["matched_keypoint_error_px"], "set_matched_keypoint_error_px": report["set_matched_keypoint_error_px"], "translation_error_mm": report["translation_error_mm"], "rotation_error_deg_raw": report["rotation_error_deg_raw"], "rotation_error_deg_symmetry_candidate_aware": report["rotation_error_deg_symmetry_candidate_aware"]}, indent=2))


if __name__ == "__main__":
    main()
