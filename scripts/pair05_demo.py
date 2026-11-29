"""05/06 camera-to-CAD demonstration, with a separately labelled simulation mode."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import numpy as np

from cad_pose_tracking import PoseTracker, _iou

ROOT = Path(__file__).resolve().parents[1]
WINDOW = "ASD 05 + 06 | Camera and Virtual Bricks"
PAIR = (4, 5)


def local(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


class FixedPairTracker:
    """One independently tracked slot per selected class; never relabel the other slot."""

    def __init__(self, confidence=.40):
        self.trackers = {cls: PoseTracker(start_conf=confidence, confirm_hits=2) for cls in PAIR}
        for tracker in self.trackers.values():
            # The UI may briefly show a marked old pose. Assembly rejects all held poses.
            tracker.POSE_HOLD_S = .40
        self.last_boxes = {}
        self.last_seen = {}

    def reset(self):
        for tracker in self.trackers.values():
            tracker.reset()
        self.last_boxes.clear()
        self.last_seen.clear()

    def update(self, observations, now):
        visible = []
        for cls, tracker in self.trackers.items():
            candidates = [item for item in observations if item["class_id"] == cls]
            previous = self.last_boxes.get(cls) if now - self.last_seen.get(cls, -100) < .7 else None
            if candidates:
                chosen = max(candidates, key=lambda item: float(item["confidence"]) +
                             (.45 * _iou(np.asarray(item["box"]), previous) if previous is not None else 0))
                self.last_boxes[cls] = np.asarray(chosen["box"]).copy()
                self.last_seen[cls] = now
                candidates = [chosen]
            tracks = tracker.update(candidates, now)
            if tracks:
                # Prefer this frame's observation over any old track kept for a few frames.
                item = max(tracks, key=lambda item: (not item["detection_held"], float(item["confidence"])))
                item = dict(item)
                item["internal_track_id"] = item["track_id"]
                item["track_id"] = cls + 1
                item["identity_basis"] = "one_expected_instance_per_class"
                visible.append(item)
        return visible


def json_tracks(tracks):
    records = []
    for item in tracks:
        record = {key: value for key, value in item.items() if key != "mask"}
        for key, value in list(record.items()):
            if isinstance(value, np.ndarray):
                record[key] = value.tolist()
            elif isinstance(value, np.generic):
                record[key] = value.item()
        records.append(record)
    return records


def save(output, stem, canvas, metadata):
    output.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("Failed to encode demo image")
    encoded.tofile(str(output / (stem + ".jpg")))
    (output / (stem + ".json")).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {output / stem}", flush=True)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--mode", choices=("camera", "simulation"), default="camera")
    result.add_argument("--source", default="0", help="Camera index, local image or video")
    result.add_argument("--synthetic-input", action="store_true",
                        help="Label supplied images/video as synthetic input; still runs actual model inference")
    result.add_argument("--loop-video", action="store_true", help="Loop a supplied video in the interactive preview")
    result.add_argument("--show", action=argparse.BooleanOptionalAction, default=False)
    result.add_argument("--preview-uncalibrated", action="store_true")
    result.add_argument("--calibration", default="configs/camera_calibration.yaml")
    result.add_argument("--seg-weights", default=next(
        (name for name in ("final_results/pair05_occlusion_best.pt", "final_results/pair05_best.pt")
         if (ROOT / name).is_file()), "final_results/best.pt"))
    result.add_argument("--rotation-weights", default="final_results/rotation_regressor_v4_occlusion_best.pt")
    result.add_argument("--device", default="0")
    result.add_argument("--conf", type=float, default=.40)
    result.add_argument("--full-frame", action="store_true")
    result.add_argument("--max-frames", type=int, default=0)
    result.add_argument("--sim-start", type=float, default=0)
    result.add_argument("--save-last", action="store_true")
    result.add_argument("--export-video", action="store_true", help="Bounded simulation-only preview video")
    result.add_argument("--output", default="final_results/pair05_demo")
    return result


def main():
    args = parser().parse_args()
    if not .1 <= args.conf <= .95 or args.max_frames < 0 or not np.isfinite(args.sim_start):
        raise SystemExit("Invalid confidence, frame limit or simulation time")
    if not args.show and args.max_frames == 0:
        args.max_frames = 120
    if args.export_video and (args.mode != "simulation" or not 1 <= args.max_frames <= 1200):
        raise SystemExit("Video export requires simulation and --max-frames between 1 and 1200")

    from cad_pose_demo import camera_parameters, frame_intrinsics, open_camera
    from cad_pose_runtime import CadPoseRuntime
    from monocular_geometry import load_pose_catalog
    from silhouette_geometry import load_metric_mesh, projected_vertex_bbox
    from pair05_geometry import PairAssemblyEstimator, demo_tracks
    from pair05_scene import PairSceneRenderer

    catalog = load_pose_catalog()
    meshes = {cls: load_metric_mesh(catalog[cls]) for cls in PAIR}
    renderer = PairSceneRenderer(meshes)
    estimator = PairAssemblyEstimator()
    tracker = FixedPairTracker(args.conf)
    calibration = None
    runtime = None
    capture = None
    cached_frame = None
    image_input = False
    source_kind = "camera"
    region = None
    mode = args.mode
    writer = None
    output = local(args.output)
    frame_id, fps = 0, 0.0
    simulation_start = time.monotonic()
    simulated_frames = 0
    last_canvas = last_metadata = None

    def close_camera():
        nonlocal capture, cached_frame
        if capture is not None:
            capture.release()
        capture, cached_frame = None, None

    def start_camera(source_override=None):
        nonlocal runtime, capture, cached_frame, calibration, image_input, region, source_kind
        source_value = args.source if source_override is None else str(source_override)
        try:
            source = int(source_value)
        except ValueError:
            source = local(source_value)
        # Never carry synthetic-image intrinsics into a physical camera on C.
        calibration_file = ("configs/camera_calibration.yaml"
                            if source_override is not None and not args.source.isdigit() else args.calibration)
        calibration = camera_parameters(local(calibration_file), args.preview_uncalibrated)
        if runtime is None:
            print("Loading actual segmentation and rotation checkpoints for live inference...", flush=True)
            print(f"Segmentation: {local(args.seg_weights)}", flush=True)
            runtime = CadPoseRuntime(args.seg_weights, args.rotation_weights, device=args.device)
        image_input = isinstance(source, Path) and source.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        source_kind = "camera" if isinstance(source, int) else "image" if image_input else "video"
        if isinstance(source, int):
            if calibration is not None and calibration.get("camera_index", source) != source:
                raise ValueError("Calibration belongs to a different camera")
            capture, cached_frame = open_camera(source)
        elif image_input:
            cached_frame = cv2.imdecode(np.fromfile(str(source), dtype=np.uint8), cv2.IMREAD_COLOR)
        else:
            capture = cv2.VideoCapture(str(source))
            ok, cached_frame = capture.read()
            if not ok:
                close_camera()
                raise RuntimeError(f"Cannot read video: {source}")
        if cached_frame is None:
            raise RuntimeError(f"Cannot read source: {source}")
        height, width = cached_frame.shape[:2]
        region = np.array([0, 0, width, height], float) if args.full_frame or image_input else (
            np.array([.12, .12, .88, .92]) * [width, height, width, height])
        tracker.reset()
        print(f"INPUT {source_kind}: actual model estimates for 05/06; "
              f"calibration={calibration_file}; calibrated={calibration is not None}; "
              "no simulated poses used.", flush=True)

    if args.show:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1440, 810)
    try:
        if mode == "camera":
            start_camera()
        else:
            print("SIMULATION TRUTH: scripted CAD poses; not model recognition or real-camera accuracy.", flush=True)
        while True:
            started = time.perf_counter()
            if mode == "simulation":
                sim_t = args.sim_start + (time.monotonic() - simulation_start if args.show else simulated_frames / 20)
                tracks, stage = demo_tracks(sim_t)
                width, height = 640, 480
                matrix = np.array([[700., 0, width / 2], [0, 700., height / 2], [0, 0, 1.]])
                for item in tracks:
                    item.setdefault("confidence", 1.0)
                    item.setdefault("track_id", item["class_id"] + 1)
                    item.setdefault("mask", None)
                    item.setdefault("detection_held", False)
                    item.setdefault("pose_held", False)
                    item.setdefault("pose_age_s", 0.0)
                    item.setdefault("pose_pending", False)
                    item["box"] = projected_vertex_bbox(meshes[item["class_id"]][0], item["pose"][:3, :3], item["pose"][:3, 3], matrix)
                source_scene = renderer.render_virtual(tracks, matrix, width, height)
                # Neutral CAD image represents the synthetic source, never a physical-camera frame.
                frame = cv2.cvtColor(cv2.cvtColor(source_scene, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
                assembly = estimator.update(tracks, sim_t)
                stats = {"source": "scripted_cad_ground_truth", "solved_poses": 2}
                calibrated = False
                simulated_frames += 1
            else:
                if cached_frame is None:
                    ok, frame = capture.read()
                    if not ok and source_kind == "video" and args.loop_video:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = capture.read()
                        tracker.reset()
                        estimator = PairAssemblyEstimator()
                    if not ok:
                        print("Source ended or camera read failed; ending preview.", flush=True)
                        break
                else:
                    frame, cached_frame = cached_frame, None
                height, width = frame.shape[:2]
                matrix = frame_intrinsics(calibration, width, height, 60)
                if calibration is not None and np.any(calibration["distortion"]):
                    frame = cv2.undistort(frame, matrix, calibration["distortion"], None, matrix)
                observations, stats = runtime.predict(frame, matrix, conf=max(.15, args.conf - .10),
                                                      roi=region, max_instances=8, allowed_classes=PAIR)
                now = time.monotonic()
                if image_input:
                    tracks = [dict(item, track_id=item["class_id"] + 1, pose_age_s=0.0,
                                   pose_held=False, detection_held=False, pose_pending=False)
                              for item in observations]
                else:
                    tracks = tracker.update(observations, now)
                assembly = estimator.update(tracks, now)
                calibrated = calibration is not None
                stage = ("合成手部遮挡样例；运行实际模型预测" if args.synthetic_input and source_kind != "camera" else
                         "只显示模型实际识别的 05 / 06；把积木放进工作区")
            info = {"mode": "simulation_truth" if mode == "simulation" else "camera_estimate",
                    "source_kind": "simulation" if mode == "simulation" else source_kind,
                    "synthetic_input": bool(args.synthetic_input and mode != "simulation" and source_kind != "camera"),
                    "fps": fps, "calibrated": calibrated, "stage_zh": stage,
                    "confidence": args.conf, "roi_xyxy": region if mode == "camera" else None,
                    "instructions": "C 摄像头 / V 仿真预演 / R 工作区 / F 全画面 / +/- 阈值 / S 截图 / Q 退出"}
            canvas = renderer.render(frame, tracks, matrix, assembly, info)
            metadata = {"format": "asd_pair05_dual_view_v1", "mode": info["mode"],
                        "source_kind": info["source_kind"],
                        "synthetic_input": info["synthetic_input"],
                        "pose_source": "scripted_ground_truth" if mode == "simulation" else "actual_model_predictions",
                        "physical_accuracy_verified": False, "physical_connection_verified": False,
                        "class_ids_1based": [5, 6], "frame_id": frame_id, "stage": stage,
                        "segmentation_weights": str(local(args.seg_weights)) if mode == "camera" else None,
                        "rotation_weights": str(local(args.rotation_weights)) if mode == "camera" else None,
                        "calibrated": calibrated, "camera_matrix": matrix.tolist(), "stats": stats,
                        "assembly": assembly, "tracks": json_tracks(tracks),
                        "note": "Simulation truth is not inference. Live poses/connection are unvalidated geometric estimates; CAD scale unverified."}
            last_canvas, last_metadata = canvas, metadata
            frame_id += 1
            if args.export_video:
                if writer is None:
                    output.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(output / "simulation_preview.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                                             20, (canvas.shape[1], canvas.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError("Cannot open bounded simulation preview writer")
                writer.write(canvas)
            if frame_id == 1 or frame_id % 60 == 0:
                print(f"frame={frame_id} mode={mode} tracks={len(tracks)} state={assembly.get('state')} fps={fps:.1f}", flush=True)
            elapsed = max(time.perf_counter() - started, 1e-6)
            fps = 1 / elapsed if not fps else .8 * fps + .2 / elapsed
            if args.show:
                cv2.imshow(WINDOW, canvas)
                wait_ms = max(1, int(50 - elapsed * 1000)) if mode == "simulation" else 1
                key = cv2.waitKey(0 if image_input and mode == "camera" else wait_ms) & 0xff
                if key in (27, ord("q")):
                    break
                if key == ord("s"):
                    save(output, datetime.now().strftime("capture_%Y%m%d_%H%M%S_%f"), canvas, metadata)
                elif key in (ord("c"), ord("v")):
                    requested = "camera" if key == ord("c") else "simulation"
                    if requested != mode or (requested == "camera" and source_kind != "camera"):
                        if args.export_video:
                            print("Mode switching disabled during simulation export.", flush=True)
                        elif requested == "camera":
                            try:
                                close_camera()
                                start_camera(source_override=args.source if args.source.isdigit() else "0")
                            except Exception as error:
                                close_camera()
                                mode = "simulation"
                                estimator = PairAssemblyEstimator()
                                simulation_start = time.monotonic()
                                simulated_frames = 0
                                print(f"Camera switch failed: {error}. Remaining in explicitly labelled simulation.", flush=True)
                            else:
                                mode = requested
                                estimator = PairAssemblyEstimator()
                        else:
                            close_camera()
                            mode = requested
                            estimator = PairAssemblyEstimator()
                            simulation_start = time.monotonic()
                            simulated_frames = 0
                elif mode == "camera" and key in (ord("+"), ord("="), ord("-"), ord("_")):
                    args.conf = float(np.clip(args.conf + (.05 if key in (ord("+"), ord("=")) else -.05), .15, .95))
                    tracker = FixedPairTracker(args.conf)
                    estimator = PairAssemblyEstimator()
                elif mode == "camera" and key == ord("f"):
                    full = np.array([0, 0, width, height], float)
                    region = np.array([.12, .12, .88, .92]) * [width, height, width, height] if np.allclose(region, full) else full
                    tracker.reset()
                    estimator = PairAssemblyEstimator()
                elif mode == "camera" and key == ord("r"):
                    title = "Select work area - ENTER / ESC"
                    x, y, w, h = cv2.selectROI(title, frame, showCrosshair=True, fromCenter=False)
                    cv2.destroyWindow(title)
                    if w >= 40 and h >= 40:
                        region = np.array([x, y, x + w, y + h], float)
                        tracker.reset()
                        estimator = PairAssemblyEstimator()
                try:
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
            if (args.max_frames and frame_id >= args.max_frames) or (image_input and mode == "camera"):
                break
    finally:
        if args.save_last and last_canvas is not None:
            save(output, "last_frame", last_canvas, last_metadata)
        if writer is not None:
            writer.release()
        close_camera()
        if args.show:
            cv2.destroyAllWindows()
    print(f"Finished {frame_id} frames.", flush=True)


if __name__ == "__main__":
    main()
