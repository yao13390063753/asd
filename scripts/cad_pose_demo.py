"""Camera preview: predicted segmentation -> v4 rotation -> CAD/mask translation."""
from __future__ import annotations

import argparse
from datetime import datetime
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".codex/ultralytics"))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import yaml

from cad_pose_runtime import CadPoseRuntime
from cad_pose_tracking import PoseTracker

WINDOW = "ASD Latest CAD Pose v4 - Q to quit"
BOX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7))


def root_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def camera_parameters(path, allow_estimated):
    if not path.is_file():
        if not allow_estimated:
            raise ValueError("Camera calibration missing. Calibrate first or explicitly use --preview-uncalibrated.")
        return None
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    matrix = np.asarray(config["camera_matrix"], dtype=float)
    distortion = np.asarray(config.get("distortion_coefficients", [0] * 5), dtype=float).reshape(-1)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
            or not np.isfinite(distortion).all() or len(distortion) not in (4, 5, 8, 12, 14)
            or config["image_width"] <= 0 or config["image_height"] <= 0):
        raise ValueError("Invalid camera calibration")
    return {**config, "matrix": matrix, "distortion": distortion}


def frame_intrinsics(calibration, width, height, hfov):
    if calibration is None:
        focal = width / (2 * math.tan(math.radians(hfov) / 2))
        return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=float)
    matrix = calibration["matrix"].copy()
    matrix[0, :] *= width / calibration["image_width"]
    matrix[1, :] *= height / calibration["image_height"]
    return matrix


def open_camera(index):
    backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY) if os.name == "nt" else (cv2.CAP_ANY,)
    for backend in backends:
        capture = cv2.VideoCapture(index, backend)
        if capture.isOpened():
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, frame = capture.read()
            if ok and frame is not None:
                print(f"Camera {index}: {capture.getBackendName()} {frame.shape[1]}x{frame.shape[0]}", flush=True)
                return capture, frame
        capture.release()
    raise RuntimeError(f"Cannot open camera {index}. Close other camera apps and check Windows camera permissions.")


@lru_cache(maxsize=8)
def font(size):
    path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
    return ImageFont.truetype(str(path), size) if path.is_file() else ImageFont.load_default(size=size)


def project(points, transform, matrix):
    xyz = (transform[:3, :3] @ points.T).T + transform[:3, 3]
    if not np.isfinite(xyz).all() or np.any(xyz[:, 2] <= 1e-6):
        return None
    pixels = (matrix @ xyz.T).T
    return np.rint(np.clip(pixels[:, :2] / pixels[:, 2:3], -100000, 100000)).astype(int)


def draw_pose(canvas, points, transform, matrix, held=False):
    pixels = project(points, transform, matrix)
    if pixels is None:
        return False
    color = (140, 180, 190) if held else (40, 220, 255)
    for a, b in BOX_EDGES:
        cv2.line(canvas, tuple(pixels[a]), tuple(pixels[b]), color, 2, cv2.LINE_AA)
    length = float(np.max(np.ptp(points, axis=0))) * 0.45
    axis_pixels = project(np.vstack((np.zeros(3), np.eye(3) * length)), transform, matrix)
    if axis_pixels is not None:
        for i, color, name in ((1, (40, 40, 255), "X"), (2, (40, 220, 40), "Y"), (3, (255, 130, 40), "Z")):
            cv2.arrowedLine(canvas, tuple(axis_pixels[0]), tuple(axis_pixels[i]), color, 2, cv2.LINE_AA)
            cv2.putText(canvas, name, tuple(axis_pixels[i]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return True


def render_preview(frame, visible, box_points, matrix, region, estimated, fps, confidence, stats, stabilized, epoch=10):
    canvas = (frame * 0.45).astype(np.uint8)
    x1, y1, x2, y2 = region.astype(int)
    canvas[y1:y2, x1:x2] = frame[y1:y2, x1:x2]
    cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), (230, 180, 60), 2)
    cv2.putText(canvas, "BRICK AREA - R to resize", (x1 + 5, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 180, 60), 1)
    records = []
    for index, item in enumerate(visible):
        cls = item["class_id"]
        track_id = item.get("track_id", index + 1)
        detection_held = item.get("detection_held", False)
        pose_held = item.get("pose_held", False)
        mask = item.get("mask")
        if mask is not None and not detection_held:
            mask = np.asarray(mask, dtype=bool)
            canvas[mask] = (0.85 * canvas[mask] + 0.15 * np.array([80, 220, 90])).astype(np.uint8)
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, (80, 220, 90), 1)
        bx1, by1, bx2, by2 = np.rint(item["box"]).astype(int)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (150, 150, 150), 1)
        cv2.putText(canvas, f"ID{track_id} class {cls + 1:02d} {item['confidence']:.2f}",
                    (max(0, bx1), max(20, by1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 220, 255), 2)
        transform = item.get("pose")
        valid = transform is not None and draw_pose(canvas, box_points[cls], np.asarray(transform), matrix, pose_held)
        record = {"track_id": int(track_id), "class_id": int(cls), "class_confidence": float(item["confidence"]),
                  "color": item.get("color"), "box_xyxy": np.asarray(item["box"]).tolist(),
                  "detection_held": bool(detection_held), "pose_status": "held" if valid and pose_held else ("estimated" if valid else "not_solved"),
                  "pose_pending": bool(item.get("pose_pending", False)), "reason": item.get("reason", ""),
                  "pose_age_s": float(item.get("pose_age_s", 0)) if valid else None,
                  "raw_bbox_fit_error": float(item["fit_error"]) if item.get("fit_error") is not None else None}
        if valid:
            transform = np.asarray(transform)
            record.update(translation_mm=(transform[:3, 3] * 1000).tolist(),
                          euler_xyz_deg=list(cv2.RQDecomp3x3(transform[:3, :3])[0]),
                          transform_model_m_to_camera_m=transform.tolist())
        records.append(record)

    height, width = frame.shape[:2]
    display = np.full((max(height + 70, 800), width + 480, 3), (28, 24, 21), dtype=np.uint8)
    display[70:70 + height, :width] = canvas
    pil = Image.fromarray(cv2.cvtColor(display, cv2.COLOR_BGR2RGB))
    painter = ImageDraw.Draw(pil)
    white, gray, yellow = (240, 244, 248), (180, 190, 200), (255, 210, 80)
    painter.text((16, 8), "最新版 v4 · 轮廓 / CAD 三维位姿", font=font(24), fill=white)
    painter.text((16, 41), "绿线：分割轮廓   黄线：三维框   彩色箭头：朝向", font=font(17), fill=gray)
    x = width + 16
    painter.text((x, 12), f"已加载新朝向权重（第 {epoch} 轮）", font=font(21), fill=white)
    painter.text((x, 48), "未标定 · 距离仅供估算预览" if estimated else "已加载标定 · 位姿仍为实验估计", font=font(20), fill=yellow)
    painter.text((x, 80), "自动分割 → 朝向预测 → CAD 位置拟合", font=font(18), fill=gray)
    solved = sum(record["pose_status"] != "not_solved" for record in records)
    painter.text((x, 115), f"候选 {stats.get('raw_detections', 0)} → 显示 {len(records)} / 位姿 {solved}", font=font(21), fill=white)
    painter.text((x, 148), f"{fps:.1f} FPS   分类阈值 {confidence:.2f}   {'防抖开启' if stabilized else '单帧模式'}", font=font(18), fill=gray)
    painter.text((x, 177), "分类置信度不代表三维位姿准确度", font=font(17), fill=gray)
    y = 218
    if not records:
        painter.text((x, y), "等待稳定目标", font=font(24), fill=yellow)
        painter.text((x, y + 42), "把积木完整放进蓝框，短暂停稳。", font=font(18), fill=gray)
        painter.text((x, y + 72), "漏检按 -；误检多按 +；按 R 调整区域。", font=font(17), fill=gray)
    for record in records[:3]:
        painter.text((x, y), f"ID{record['track_id']}   类别 {record['class_id'] + 1:02d}   分类 {record['class_confidence']:.2f}", font=font(21), fill=white)
        if record["pose_status"] == "not_solved":
            reason = "轮廓 / CAD 拟合未通过"
            if record["pose_pending"]:
                reason = "位姿突变，等待连续确认"
            if record["detection_held"]:
                reason = "目标暂时丢失"
            painter.text((x, y + 34), "位姿未解出：" + reason, font=font(18), fill=yellow)
        else:
            xyz = " / ".join(f"{v:.1f}" for v in record["translation_mm"])
            angles = " / ".join(f"{v:.0f}" for v in record["euler_xyz_deg"])
            painter.text((x, y + 33), f"估计 X/Y/Z：{xyz} mm", font=font(18), fill=yellow)
            painter.text((x, y + 63), f"估计转角 X/Y/Z：{angles}°", font=font(18), fill=yellow)
            if record["pose_status"] == "held":
                painter.text((x, y + 93), f"短暂保留旧位姿：{record['pose_age_s'] * 1000:.0f} ms", font=font(16), fill=gray)
        y += 140
    bottom = display.shape[0] - 105
    painter.text((x, bottom), "R 选区域 / F 全画面   + / - 调阈值", font=font(18), fill=white)
    painter.text((x, bottom + 32), "Q / Esc 退出    S 保存画面和位姿", font=font(18), fill=white)
    painter.text((x, bottom + 64), "相机坐标：X 向右，Y 向下，Z 向前", font=font(17), fill=gray)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR), records


def save_result(output, name, canvas, metadata):
    output.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", canvas)
    if not ok:
        raise RuntimeError("Failed to encode preview")
    encoded.tofile(str(output / (name + ".jpg")))
    (output / (name + ".json")).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {output / name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0")
    parser.add_argument("--seg-weights", default="final_results/best.pt")
    parser.add_argument("--rotation-weights", default="final_results/rotation_regressor_v4_occlusion_best.pt")
    parser.add_argument("--calibration", default="configs/camera_calibration.yaml")
    parser.add_argument("--preview-uncalibrated", action="store_true")
    parser.add_argument("--hfov-deg", type=float, default=60)
    parser.add_argument("--conf", type=float, default=0.50)
    parser.add_argument("--device", default="0")
    parser.add_argument("--show", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stabilize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--full-frame", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-instances", type=int, default=8)
    parser.add_argument("--save-last", action="store_true")
    parser.add_argument("--output", default="final_results/cad_pose_preview")
    args = parser.parse_args()
    if not (0 < args.conf <= 1 and 10 <= args.hfov_deg <= 150 and args.max_instances > 0):
        raise SystemExit("Invalid confidence, camera field of view, or instance limit")
    calibration = camera_parameters(root_path(args.calibration), args.preview_uncalibrated)
    print("LATEST ROUTE: YOLO segmentation + v4 rotation regressor + CAD/mask translation", flush=True)
    print(f"Rotation checkpoint: {root_path(args.rotation_weights)}", flush=True)
    if calibration is None:
        print("UNCALIBRATED PREVIEW: assumed horizontal FOV; XYZ values are NOT measurements.", flush=True)
    runtime = CadPoseRuntime(root_path(args.seg_weights), root_path(args.rotation_weights), device=args.device)
    try:
        source = int(args.source)
    except ValueError:
        source = root_path(args.source)
    image_input = isinstance(source, Path) and source.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    capture = None
    if image_input:
        frame = cv2.imread(str(source))
    elif isinstance(source, int):
        if calibration is not None and calibration.get("camera_index", source) != source:
            raise SystemExit("Calibration belongs to a different camera index")
        capture, frame = open_camera(source)
    else:
        capture = cv2.VideoCapture(str(source))
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise SystemExit(f"Cannot read input {source}")
    if frame is None:
        raise SystemExit(f"Cannot read input {source}")
    height, width = frame.shape[:2]
    full_region = np.array([0, 0, width, height], dtype=float)
    default_region = np.array([0.15, 0.20, 0.85, 0.90]) * np.array([width, height, width, height])
    region = full_region.copy() if args.full_frame or image_input else default_region.copy()
    stabilized = args.stabilize and not image_input
    tracker = PoseTracker(start_conf=args.conf)
    maps, previous_size = None, None
    frame_id, fps = 0, 0.0
    if args.show:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1280, 800)
    try:
        while frame is not None:
            started = time.perf_counter()
            height, width = frame.shape[:2]
            matrix = frame_intrinsics(calibration, width, height, args.hfov_deg)
            if calibration is not None and np.any(calibration["distortion"]):
                if previous_size != (width, height):
                    maps = cv2.initUndistortRectifyMap(matrix, calibration["distortion"], None, matrix, (width, height), cv2.CV_32FC1)
                    previous_size = (width, height)
                frame = cv2.remap(frame, *maps, interpolation=cv2.INTER_LINEAR)
            continuation_conf = max(0.1, args.conf - 0.15) if stabilized else args.conf
            observations, stats = runtime.predict(frame, matrix, conf=continuation_conf, roi=region, max_instances=args.max_instances)
            visible = tracker.update(observations) if stabilized else observations
            canvas, records = render_preview(frame, visible, runtime.box_points, matrix, region, calibration is None,
                                              fps, args.conf, stats, stabilized, epoch=runtime.checkpoint_info.get("epoch", "?"))
            elapsed = time.perf_counter() - started
            fps = (1 / max(elapsed, 1e-6)) if not fps else (0.8 * fps + 0.2 / max(elapsed, 1e-6))
            metadata = {"format": "asd_cad_pose_experimental_preview_v1", "frame_id": frame_id,
                        "route": "predicted_mask_and_class__v4_rotation__cad_translation",
                        "segmentation_weights": str(root_path(args.seg_weights)), "rotation_weights": str(root_path(args.rotation_weights)),
                        "calibrated": calibration is not None, "intrinsics_source": str(root_path(args.calibration)) if calibration else "assumed_horizontal_fov",
                        "assumed_hfov_deg": args.hfov_deg if calibration is None else None, "camera_matrix": matrix.tolist(),
                        "frame_undistorted": calibration is not None and bool(np.any(calibration["distortion"])),
                        "coordinate_frame": "camera_opencv_x_right_y_down_z_forward", "roi_xyxy": region.tolist(),
                        "start_conf": args.conf, "continuation_conf": continuation_conf, "stabilized": stabilized,
                        "stats": stats, "detections": records,
                        "note": "Experimental estimates. Physical CAD scale and real-camera accuracy are not verified. No ground-truth class or masks were used."}
            frame_id += 1
            if image_input:
                save_result(root_path(args.output), source.stem + "_cad_pose", canvas, metadata)
            if frame_id == 1 or frame_id % 60 == 0:
                print(f"frames={frame_id} raw={stats.get('raw_detections', 0)} visible={len(records)} poses={sum(r['pose_status'] != 'not_solved' for r in records)} fps={fps:.1f}", flush=True)
            if args.show:
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKey(0 if image_input else 1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    save_result(root_path(args.output), datetime.now().strftime("capture_%Y%m%d_%H%M%S_%f"), canvas, metadata)
                elif key in (ord("+"), ord("="), ord("-"), ord("_")):
                    args.conf = round(float(np.clip(args.conf + (0.05 if key in (ord("+"), ord("=")) else -0.05), 0.15, 0.95)), 2)
                    tracker.start_conf = args.conf
                    tracker.reset()
                elif key == ord("f"):
                    region = default_region.copy() if np.allclose(region, full_region) else full_region.copy()
                    tracker.reset()
                elif key == ord("r"):
                    title = "Select brick area - ENTER confirm / ESC cancel"
                    rx, ry, rw, rh = cv2.selectROI(title, frame, showCrosshair=True, fromCenter=False)
                    cv2.destroyWindow(title)
                    if rw >= 40 and rh >= 40:
                        region = np.array([rx, ry, rx + rw, ry + rh], dtype=float)
                        tracker.reset()
                try:
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
            if image_input or (args.max_frames and frame_id >= args.max_frames):
                break
            ok, frame = capture.read()
            if not ok:
                break
        if args.save_last and frame_id:
            save_result(root_path(args.output), "last_frame", canvas, metadata)
    finally:
        if capture is not None:
            capture.release()
        cv2.destroyAllWindows()
    print(f"Processed {frame_id} frames with the NEW v4 rotation/CAD route.", flush=True)


if __name__ == "__main__":
    main()
