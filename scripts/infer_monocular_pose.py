"""Estimate known-brick 6D poses from one RGB camera using keypoints plus PnP."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".codex/ultralytics"))

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from monocular_geometry import (
    camera_matrix,
    load_pose_catalog,
    model_box_keypoints,
    project_points,
    solve_pnp_pose,
)


BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def root_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_calibration(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(
            f"Camera calibration not found: {path}. Run scripts/calibrate_webcam.py first."
        )
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    matrix = np.asarray(config["camera_matrix"], dtype=np.float64)
    distortion = np.asarray(config.get("distortion_coefficients", [0, 0, 0, 0, 0]), dtype=np.float64)
    if matrix.shape != (3, 3):
        raise SystemExit("camera_matrix in calibration must be 3x3")
    return {**config, "matrix": matrix, "distortion": distortion}


def scaled_intrinsics(calibration: dict, width: int, height: int) -> np.ndarray:
    matrix = calibration["matrix"].copy()
    sx = width / float(calibration["image_width"])
    sy = height / float(calibration["image_height"])
    matrix[0, 0] *= sx
    matrix[0, 2] *= sx
    matrix[1, 1] *= sy
    matrix[1, 2] *= sy
    return matrix


def draw_pose(canvas: np.ndarray, points_model_m: np.ndarray, transform: np.ndarray,
              intrinsics: np.ndarray, label: str) -> None:
    pixels, depth = project_points(points_model_m, transform, intrinsics)
    if np.any(depth <= 0) or not np.all(np.isfinite(pixels)):
        return
    points = np.rint(pixels).astype(int)
    for start, end in BOX_EDGES:
        cv2.line(canvas, tuple(points[start]), tuple(points[end]), (40, 220, 255), 2, cv2.LINE_AA)
    origin = tuple(points[0])
    cv2.putText(canvas, label, (origin[0], max(20, origin[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 3, cv2.LINE_AA)
    cv2.putText(canvas, label, (origin[0], max(20, origin[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 220, 255), 1, cv2.LINE_AA)


def frame_poses(result, frame: np.ndarray, models: dict[int, dict], intrinsics: np.ndarray,
                distortion: np.ndarray, keypoint_conf: float, max_rmse: float,
                pnp_flag: int = cv2.SOLVEPNP_SQPNP) -> tuple[list[dict], np.ndarray]:
    canvas = frame.copy()
    bricks: list[dict] = []
    if result.boxes is None or result.keypoints is None:
        return bricks, canvas
    classes = result.boxes.cls.detach().cpu().numpy().astype(int)
    confidences = result.boxes.conf.detach().cpu().numpy()
    keypoints = result.keypoints.xy.detach().cpu().numpy()
    keypoint_scores = result.keypoints.conf
    if keypoint_scores is None:
        keypoint_scores_np = np.ones(keypoints.shape[:2], dtype=np.float32)
    else:
        keypoint_scores_np = keypoint_scores.detach().cpu().numpy()
    for detection_id, (class_id, confidence, image_points, scores) in enumerate(
        zip(classes, confidences, keypoints, keypoint_scores_np)
    ):
        if class_id not in models:
            continue
        object_points = model_box_keypoints(models[class_id])
        valid = (
            (scores >= keypoint_conf)
            & np.isfinite(image_points[:, 0])
            & np.isfinite(image_points[:, 1])
        )
        if int(valid.sum()) < 4:
            continue
        try:
            transform, inlier_ids, rmse = solve_pnp_pose(
                object_points[valid], image_points[valid], intrinsics, distortion,
                reprojection_error_px=max_rmse,
                flags=pnp_flag,
            )
        except ValueError:
            continue
        if rmse > max_rmse:
            continue
        name = str(models[class_id]["name"])
        translation = transform[:3, 3]
        bricks.append(
            {
                "track_id": detection_id,
                "class_id": int(class_id),
                "class_name": name,
                "confidence": float(confidence),
                "color": None,
                "pose_source": "yolo_8_corner_keypoints_opencv_sqpnp" if pnp_flag == cv2.SOLVEPNP_SQPNP else "yolo_8_corner_keypoints_opencv_epnp",
                "reprojection_rmse_px": rmse,
                "keypoint_inliers": int(len(inlier_ids)),
                "pose": {
                    "translation_m": [float(x) for x in translation],
                    "rotation_matrix": [[float(x) for x in row] for row in transform[:3, :3]],
                    "transform_model_m_to_camera_m": [[float(x) for x in row] for row in transform],
                },
            }
        )
        draw_pose(
            canvas, object_points, transform, intrinsics,
            f"{name} {float(confidence):.2f} z={translation[2] * 1000:.1f}mm rmse={rmse:.1f}px",
        )
    return bricks, canvas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="final_results/monocular_pose_best.pt")
    parser.add_argument("--source", default="0", help="camera index, image, or video")
    parser.add_argument("--calibration", default="configs/camera_calibration.yaml")
    parser.add_argument("--output", default="final_results/monocular_pose_predictions")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--keypoint-conf", type=float, default=0.25)
    parser.add_argument("--max-rmse", type=float, default=8.0)
    parser.add_argument("--pnp-method", choices=("sqpnp", "epnp"), default="sqpnp")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means unlimited")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    weights = root_path(args.weights)
    if not weights.is_file():
        raise SystemExit(f"Monocular pose weights not found: {weights}")
    calibration = load_calibration(root_path(args.calibration))
    models = load_pose_catalog()
    model = YOLO(str(weights))
    pnp_flag = cv2.SOLVEPNP_SQPNP if args.pnp_method == "sqpnp" else cv2.SOLVEPNP_EPNP
    try:
        source: int | str = int(args.source)
    except ValueError:
        source = str(root_path(args.source))
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    image_input = isinstance(source, str) and Path(source).suffix.lower() in image_suffixes
    still = cv2.imread(source, cv2.IMREAD_COLOR) if image_input else None
    capture = None if image_input else cv2.VideoCapture(source)
    if image_input and still is None:
        raise SystemExit(f"Could not read image: {source}")
    if capture is not None and not capture.isOpened():
        raise SystemExit(f"Could not open input: {source}")
    output = root_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    jsonl_path = output / "pose_frames.jsonl"
    writer = None
    frame_id = 0
    with jsonl_path.open("w", encoding="utf-8") as jsonl:
        try:
            while True:
                if image_input:
                    if frame_id:
                        break
                    frame = still
                else:
                    ok, frame = capture.read()
                    if not ok:
                        break
                height, width = frame.shape[:2]
                intrinsics = scaled_intrinsics(calibration, width, height)
                result = model.predict(frame, conf=args.conf, device=args.device, verbose=False)[0]
                bricks, canvas = frame_poses(
                    result, frame, models, intrinsics, calibration["distortion"],
                    args.keypoint_conf, args.max_rmse, pnp_flag,
                )
                record = {
                    "schema_version": "1.0",
                    "frame_id": frame_id,
                    "timestamp_s": time.time(),
                    "coordinate_frame": "camera_opencv_x_right_y_down_z_forward",
                    "bricks": bricks,
                    "assembly": {"connections": []},
                }
                jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
                jsonl.flush()
                if image_input:
                    cv2.imwrite(str(output / f"{Path(source).stem}_pose.jpg"), canvas)
                elif writer is None and not isinstance(source, int):
                    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
                    writer = cv2.VideoWriter(
                        str(output / "pose_prediction.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                        fps, (width, height)
                    )
                if writer is not None:
                    writer.write(canvas)
                if args.show:
                    cv2.imshow("ASD Monocular 6D Pose - q to quit", canvas)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                frame_id += 1
                if args.max_frames and frame_id >= args.max_frames:
                    break
        finally:
            if capture is not None:
                capture.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()
    print(f"processed_frames={frame_id} output={output} jsonl={jsonl_path}")


if __name__ == "__main__":
    main()
