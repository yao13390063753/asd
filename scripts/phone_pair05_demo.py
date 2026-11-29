"""Local phone camera -> existing 05/06 inference and CAD view, without recording."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from pair05_demo import FixedPairTracker, PAIR, ROOT, json_tracks, local, save
from pair05_scene import PairSceneRenderer, _font

WINDOW = "ASD Phone Camera | 05 + 06 | Q to quit"


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8443)
    p.add_argument("--show", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seg-weights", default="final_results/pair05_real_best.pt")
    p.add_argument("--rotation-weights", default="final_results/rotation_regressor_v4_occlusion_best.pt")
    p.add_argument("--device", default="0")
    p.add_argument("--conf", type=float, default=.40)
    p.add_argument("--calibration", help="Optional calibration for this exact phone lens/orientation; never uses PC calibration")
    p.add_argument("--hfov", type=float, default=60., help="Uncalibrated horizontal FOV assumption, not measured")
    p.add_argument("--full-frame", action="store_true")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--max-seconds", type=float, default=0)
    p.add_argument("--save-last", action="store_true", help="Explicitly save last processed image and metadata")
    p.add_argument("--output", default="final_results/phone_camera")
    return p


def waiting_canvas(url, qr, message):
    canvas = Image.new("RGB", (1440, 810), (16, 26, 40))
    draw = ImageDraw.Draw(canvas)
    draw.text((48, 35), "手机摄像头 → 电脑识别 → 虚拟积木", font=_font(34), fill="#edf4fa")
    draw.text((48, 94), message, font=_font(23), fill="#ffd18c")
    canvas.paste(qr.resize((390, 390), Image.Resampling.NEAREST), (48, 165))
    lines = ["1. iPhone 与电脑连接同一个 Wi-Fi", "2. 用相机扫码，在 Safari 中打开", "3. 首次按页面说明安装本项目连接证书",
             "4. 点击“开始采集”，允许后置摄像头", "5. 将手机朝向桌面，电脑自动开始识别", "Q / Esc 退出；连接中断后清空旧目标"]
    for index, line in enumerate(lines):
        draw.text((485, 180 + index * 62), line, font=_font(24), fill="#dde9f4")
    draw.text((48, 600), "连接地址（每次启动更新，请重新扫码）：", font=_font(21), fill="#acbed0")
    # Token is local session authentication, displayed only on the local connection screen.
    for index, line in enumerate([url[:105], url[105:]]):
        draw.text((48, 640 + index * 29), line, font=_font(17), fill="#cdebf0")
    draw.text((48, 744), "手机只拍摄；模型在本机运行。3D / 插合仍是实验估计，未完成实物验证。", font=_font(20), fill="#acbed0")
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def main():
    args = parser().parse_args()
    if not .1 <= args.conf <= .95 or not 15 <= args.hfov <= 150:
        raise SystemExit("Invalid confidence or assumed field of view")
    if args.max_frames < 0 or not np.isfinite(args.max_seconds) or args.max_seconds < 0 or not 0 <= args.port <= 65535:
        raise SystemExit("Invalid frame/time limit or port")
    if not local(args.seg_weights).is_file() or not local(args.rotation_weights).is_file():
        raise SystemExit("Missing local checkpoint. Supply the runtime assets; no weights are downloaded automatically.")
    import qrcode
    from phone_camera_bridge import PhoneCameraBridge
    from cad_pose_demo import camera_parameters, frame_intrinsics
    from cad_pose_runtime import CadPoseRuntime
    from monocular_geometry import load_pose_catalog
    from silhouette_geometry import load_metric_mesh
    from pair05_geometry import PairAssemblyEstimator

    output = local(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # These files contain a private TLS key and session URL and are Git-ignored.
    bridge = PhoneCameraBridge(host=args.host, port=args.port, state_dir=output / "connection",
                               page_path=Path(__file__).with_name("phone_camera.html"))
    frames = 0
    started = time.monotonic()
    last_canvas = last_metadata = None
    previous_shape = previous_generation = None
    tracker = FixedPairTracker(args.conf)
    estimator = PairAssemblyEstimator()
    fps = 0.
    last_result_at = None
    waiting = True

    def discard_and_poll(message):
        # Slow inference must not leave an old pose onscreen or starve Q/close events.
        nonlocal standby, waiting, estimator, last_result_at, fps
        tracker.reset()
        estimator = PairAssemblyEstimator()
        waiting, last_result_at, fps = True, None, 0.
        bridge.set_status("waiting", message)
        standby = waiting_canvas(url, qr, message)
        if args.show:
            cv2.imshow(WINDOW, standby)
            key = cv2.waitKey(1) & 0xff
            return key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
        return False

    try:
        bridge.start()
        url = bridge.urls[0]
        qr = qrcode.make(url).convert("RGB")
        qr.save(output / "connect_phone.png")
        connection = {"urls": bridge.urls, "local_url": bridge.local_url,
                      "pid": __import__("os").getpid(), "started": datetime.now().isoformat(),
                      "source": "phone_camera", "records_video": False,
                      "certificate_sha256": bridge.public_status().get("certificate_sha256")}
        (output / "connection.json").write_text(json.dumps(connection, ensure_ascii=False, indent=2), encoding="utf-8")
        print("PHONE CAMERA: connect the phone to the same Wi-Fi, then open:", flush=True)
        for address in bridge.urls:
            print(address, flush=True)
        print(f"Certificate SHA256: {connection['certificate_sha256']}", flush=True)
        print(f"Segmentation: {local(args.seg_weights)}", flush=True)
        bridge.set_status("loading", "电脑正在加载识别模型，请稍候")
        standby = waiting_canvas(url, qr, "正在加载模型；可先扫码连接手机")
        if args.show:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, 1440, 810)
            cv2.imshow(WINDOW, standby)
            cv2.waitKey(1)
        calibration = camera_parameters(local(args.calibration), False) if args.calibration else None
        catalog = load_pose_catalog()
        renderer = PairSceneRenderer({cls: load_metric_mesh(catalog[cls]) for cls in PAIR})
        runtime = CadPoseRuntime(args.seg_weights, args.rotation_weights, device=args.device)
        bridge.set_status("waiting", "电脑已就绪，等待手机点击开始采集")
        standby = waiting_canvas(url, qr, "电脑已就绪，等待手机画面")
        print("READY: waiting for phone frames; physical PC camera is not opened.", flush=True)
        while not args.max_seconds or time.monotonic() - started < args.max_seconds:
            ok, frame = bridge.read(timeout=.05)
            if ok:
                generation = bridge.last_read_generation
                sequence = bridge.last_read_sequence
                received_at = bridge.last_read_received_at
                height, width = frame.shape[:2]
                shape = (height, width)
                if shape != previous_shape or generation != previous_generation or waiting:
                    tracker.reset()
                    estimator = PairAssemblyEstimator()
                    previous_shape, previous_generation = shape, generation
                if calibration is not None:
                    calibrated_ratio = calibration["image_width"] / calibration["image_height"]
                    if abs((width / height) / calibrated_ratio - 1) > .02:
                        raise ValueError("Phone orientation/aspect changed: calibration no longer matches; restart without --calibration")
                matrix = frame_intrinsics(calibration, width, height, args.hfov)
                if calibration is not None and np.any(calibration["distortion"]):
                    frame = cv2.undistort(frame, matrix, calibration["distortion"], None, matrix)
                region = np.array([0, 0, width, height], float) if args.full_frame else (
                    np.array([.12, .12, .88, .92]) * [width, height, width, height])
                inference_start = time.monotonic()
                observations, stats = runtime.predict(frame, matrix, conf=max(.15, args.conf - .10),
                                                      roi=region, max_instances=8, allowed_classes=PAIR)
                now = time.monotonic()
                if bridge.stream_generation != generation or now - received_at > 2.:
                    if discard_and_poll("输入已停止或处理超时；旧目标已清空，等待新画面"):
                        break
                    continue
                tracks = tracker.update(observations, now)
                assembly = estimator.update(tracks, now)
                if last_result_at is not None:
                    current_fps = 1 / max(now - last_result_at, 1e-6)
                    fps = current_fps if not fps else .8 * fps + .2 * current_fps
                last_result_at = now
                info = {"mode": "camera_estimate", "source_kind": "phone", "synthetic_input": False,
                        "fps": fps, "calibrated": calibration is not None, "confidence": args.conf,
                        "stage_zh": "手机实时画面 · 电脑本地识别", "roi_xyxy": region,
                        "instructions": "手机页面停止采集 / +/- 阈值 / S 截图 / Q 退出"}
                canvas = renderer.render(frame, tracks, matrix, assembly, info)
                metadata = {"format": "asd_pair05_phone_v1", "source_kind": "phone_camera",
                            "pose_source": "actual_model_predictions", "frame_id": frames,
                            "input_sequence": sequence, "input_received_at": received_at,
                            "stream_generation": generation, "image_size": [width, height],
                            "segmentation_weights": str(local(args.seg_weights)), "confidence": args.conf,
                            "physical_accuracy_verified": False, "physical_connection_verified": False,
                            "calibrated": calibration is not None, "camera_matrix": matrix.tolist(),
                            "inference_ms": (now - inference_start) * 1000, "stats": stats,
                            "tracks": json_tracks(tracks), "assembly": assembly, "fps": fps}
                if not bridge.publish(canvas, metadata, generation=generation):
                    if discard_and_poll("输入已停止或结果已过期；旧目标已清空，等待新画面"):
                        break
                    continue
                bridge.set_status("running", "手机画面已接入，电脑正在识别 05 / 06")
                last_canvas, last_metadata = canvas, metadata
                standby = canvas
                waiting = False
                frames += 1
                if frames == 1 or frames % 60 == 0:
                    print(f"phone frame={frames} shape={width}x{height} tracks={len(tracks)} fps={fps:.1f}", flush=True)
            elif bridge.last_frame_age is None or bridge.last_frame_age > 1.5:
                if not waiting:
                    tracker.reset()
                    estimator = PairAssemblyEstimator()
                    last_result_at = None
                    fps = 0.
                    standby = waiting_canvas(url, qr, "手机画面已暂停 / 断开；旧目标已清空，等待重新连接")
                    bridge.set_status("waiting", "手机画面已暂停 / 断开，请在手机页面重新开始采集")
                waiting = True
            if args.show:
                cv2.imshow(WINDOW, standby)
                key = cv2.waitKey(1) & 0xff
                if key in (27, ord("q")):
                    break
                if key in (ord("+"), ord("="), ord("-"), ord("_")):
                    args.conf = float(np.clip(args.conf + (.05 if key in (ord("+"), ord("=")) else -.05), .15, .95))
                    tracker = FixedPairTracker(args.conf)
                    estimator = PairAssemblyEstimator()
                if key == ord("s") and last_canvas is not None and not waiting:
                    save(output, datetime.now().strftime("phone_%Y%m%d_%H%M%S"), last_canvas, last_metadata)
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            if args.max_frames and frames >= args.max_frames:
                break
        if args.save_last and last_canvas is not None:
            save(output, "last_frame", last_canvas, last_metadata)
    finally:
        bridge.stop()
        if args.show:
            cv2.destroyAllWindows()
    print(f"Finished {frames} actual phone-input inference frames.", flush=True)


if __name__ == "__main__":
    main()
