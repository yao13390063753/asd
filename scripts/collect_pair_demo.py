"""User-labelled, local-only real pair clips; no model inference or training.

Importing this module and running --help never opens a camera. A clip is usable
only when its metadata has capture_completed=true AND valid_example=true.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
FPS = 10
CLIP_SECONDS = 8.0
COUNTDOWN_SECONDS = 3.0
MAX_FRAMES = 80
MIN_VALID_FRAMES = 40
MAX_CLIPS = 60
MIN_FREE_BYTES = 1024 ** 3
STATES = {
    0: ("background", "背景／没有积木"),
    1: ("a_only", "只有 A"),
    2: ("b_only", "只有 B"),
    3: ("separate", "A、B 都在，但彼此分离"),
    4: ("below_connection_standard", "未达到约定连接标准"),
    5: ("connected", "达到约定连接标准"),
    6: ("uncertain", "连接处被遮挡／视觉无法判断"),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def central_roi(width: int, height: int) -> tuple[int, int, int, int]:
    """Central 70% in each dimension, even dimensions for MJPG encoding."""
    return normalize_roi((width * .15, height * .15, width * .7, height * .7), width, height)


def normalize_roi(roi, width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = (int(v) for v in roi)
    x, y = max(0, x), max(0, y)
    w, h = min(w, width - x), min(h, height - y)
    w, h = w // 2 * 2, h // 2 * 2
    if w < 2 or h < 2:
        raise ValueError("工作区域太小或超出画面")
    return x, y, w, h


def free_bytes(path: Path) -> int:
    while not path.exists():
        parent = path.parent
        if parent == path:
            raise OSError("无法检查输出磁盘空间")
        path = parent
    return shutil.disk_usage(path).free


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class ClipState:
    """Small camera-independent recording state machine and metadata contract."""

    def __init__(self, class_a: int, class_b: int, connection_rule: str):
        if not all(1 <= v <= 20 for v in (class_a, class_b)):
            raise ValueError("积木类别编号必须是 1 到 20")
        if not connection_rule.strip():
            raise ValueError("必须先填写约定连接标准 --connection-rule")
        self.class_a, self.class_b = class_a, class_b
        self.connection_rule = connection_rule.strip()
        self.session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:12]
        self.state = 0
        self.split = "train"
        self.phase = "idle"
        self.clips_started = 0
        self.armed_at = 0.0
        self.started_at = 0.0
        self.last_frame_at = None
        self.metadata = None

    def select_state(self, value: int) -> bool:
        if self.phase != "idle" or value not in STATES:
            return False
        self.state = value
        return True

    def toggle_split(self) -> bool:
        if self.phase != "idle":
            return False
        self.split = "test" if self.split == "train" else "train"
        return True

    def arm(self, now: float, available_bytes: int, dimensions, roi) -> dict:
        if self.phase != "idle":
            raise ValueError("请先停止当前片段，再改变状态")
        if self.clips_started >= MAX_CLIPS:
            raise ValueError("本次已达到 60 个片段上限，请结束本次会话")
        if available_bytes < MIN_FREE_BYTES:
            raise ValueError("剩余磁盘空间不足 1 GiB，不能开始采集")
        self.clips_started += 1
        self.phase = "countdown"
        self.armed_at = now
        self.last_frame_at = None
        self.metadata = {
            "schema_version": 1,
            "session_id": self.session_id,
            "clip_id": str(uuid.uuid4()),
            "split": self.split,
            "split_unit": "whole_clip_no_random_frame_split",
            "label_source": "human_selected_not_model_prediction",
            "class_ids_1based": {"a": self.class_a, "b": self.class_b},
            "state_id": self.state,
            "state": STATES[self.state][0],
            "state_zh": STATES[self.state][1],
            "connected": None if self.state == 6 else self.state == 5,
            "connection_rule": self.connection_rule,
            "armed_at_utc": utc_now(),
            "recording_started_at_utc": None,
            "source_dimensions": {"width": dimensions[0], "height": dimensions[1]},
            "roi_xywh": list(roi),
            "video_dimensions": {"width": roi[2], "height": roi[3]},
            "video_file": "clip.avi",
            "nominal_fps": FPS,
            "target_duration_s": CLIP_SECONDS,
            "max_frames": MAX_FRAMES,
            "min_valid_frames": MIN_VALID_FRAMES,
            "frame_times_s": [],
            "frame_count": 0,
            "completed": False,
            "capture_completed": False,
            "valid_example": False,
            "quality_reason": "not_evaluated",
            "stop_reason": "in_progress",
        }
        return self.metadata

    def begin(self, now: float) -> None:
        if self.phase != "countdown" or now - self.armed_at < COUNTDOWN_SECONDS:
            raise ValueError("尚未完成倒计时")
        self.phase = "recording"
        self.started_at = now
        self.metadata["recording_started_at_utc"] = utc_now()

    def frame_due(self, now: float) -> bool:
        return (self.phase == "recording"
                and 0 <= now - self.started_at < CLIP_SECONDS
                and len(self.metadata["frame_times_s"]) < MAX_FRAMES
                and (self.last_frame_at is None or now - self.last_frame_at >= 1.0 / FPS))

    def note_frame(self, now: float) -> None:
        if not self.frame_due(now):
            raise ValueError("当前不允许保存帧")
        self.metadata["frame_times_s"].append(round(now - self.started_at, 6))
        self.metadata["frame_count"] += 1
        self.last_frame_at = now

    def finish(self, now: float, reason: str) -> dict:
        if self.phase == "idle":
            raise ValueError("当前没有片段")
        elapsed = max(0.0, now - self.started_at) if self.phase == "recording" else 0.0
        complete = self.phase == "recording" and reason == "duration_reached" and elapsed >= CLIP_SECONDS
        enough_frames = self.metadata["frame_count"] >= MIN_VALID_FRAMES
        quality_reason = "incomplete_capture" if not complete else "ok" if enough_frames else "insufficient_frames"
        self.metadata.update({"completed": complete, "capture_completed": complete,
                              "valid_example": complete and enough_frames,
                              "quality_reason": quality_reason,
                              "elapsed_recording_s": round(elapsed, 6),
                              "finished_at_utc": utc_now(), "stop_reason": reason})
        self.phase = "idle"
        return self.metadata


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="固定两块积木的真实片段采集；仅空格开始保存，不训练、不推理。")
    result.add_argument("--class-a", type=int, choices=range(1, 21), required=True, help="A 的一基类别编号；允许 A 与 B 相同")
    result.add_argument("--class-b", type=int, choices=range(1, 21), required=True, help="B 的一基类别编号")
    result.add_argument("--connection-rule", required=True, help="用户约定的连接判定规则；接触或插入到什么程度算连接，由此规则决定")
    result.add_argument("--source", type=int, default=0, help="摄像头编号，默认 0")
    result.add_argument("--backend", type=str.upper, choices=("AUTO", "DSHOW", "MSMF", "ANY"), default="AUTO")
    result.add_argument("--output", type=Path, default=Path("data/real_pair_demo"))
    result.add_argument("--show", action=argparse.BooleanOptionalAction, default=True,
                        help="显示采集界面（默认开启）；无界面采集不受支持，不能自动保存")
    return result


def open_camera(cv2, source: int, backend: str):
    names = (["DSHOW", "MSMF", "ANY"] if os.name == "nt" else ["ANY"]) if backend == "AUTO" else [backend]
    for name in names:
        capture = cv2.VideoCapture(source, getattr(cv2, "CAP_" + name))
        if capture.isOpened():
            return capture, name
        capture.release()
    raise RuntimeError(f"无法打开摄像头 {source}；尝试 --backend MSMF 或 --backend DSHOW")


def run(args) -> None:
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    state = ClipState(args.class_a, args.class_b, args.connection_rule)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if free_bytes(output) < MIN_FREE_BYTES:
        raise RuntimeError("剩余磁盘空间不足 1 GiB")
    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
    if not font_path.is_file():
        raise RuntimeError("找不到中文字体 msyh.ttc；需要 Windows 微软雅黑字体以显示中文操作提示")
    font = ImageFont.truetype(str(font_path), 20)
    capture = None
    writer = None
    metadata_path = None
    reason = "user_quit"
    title = "ASD Pair Clip Collector"
    notice = "先选择状态并摆好积木；空格开始 3 秒倒计时。"

    def finish(stop_reason):
        nonlocal writer, metadata_path
        if writer is not None:
            writer.release()
            writer = None
        if state.phase != "idle":
            data = state.finish(time.monotonic(), stop_reason)
            if metadata_path is not None:
                write_json(metadata_path, data)
                print(f"片段：{metadata_path}；采集完成={data['capture_completed']}；有效={data['valid_example']}；"
                      f"帧数={data['frame_count']}；质量={data['quality_reason']}")
        metadata_path = None

    try:
        capture, actual_backend = open_camera(cv2, args.source, args.backend)
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        roi = None
        source_dimensions = None
        while True:
            ok, frame = capture.read()
            now = time.monotonic()
            if not ok:
                reason = "camera_read_failed"
                raise RuntimeError("摄像头读取失败；当前未完成片段不会作为有效样本")
            h, w = frame.shape[:2]
            if source_dimensions is not None and source_dimensions != (w, h):
                reason = "camera_dimensions_changed"
                raise RuntimeError("摄像头分辨率改变；请重新启动采集")
            source_dimensions = (w, h)
            roi = central_roi(w, h) if roi is None else roi
            if state.phase == "countdown" and now - state.armed_at >= COUNTDOWN_SECONDS:
                if free_bytes(output) < MIN_FREE_BYTES:
                    finish("insufficient_disk_space")
                    notice = "空间不足，已取消；未完成片段无效。"
                else:
                    writer = cv2.VideoWriter(str(metadata_path.parent / "clip.avi"),
                                             cv2.VideoWriter_fourcc(*"MJPG"), FPS, (roi[2], roi[3]))
                    if not writer.isOpened():
                        reason = "video_writer_failed"
                        raise RuntimeError("无法创建本地视频文件")
                    state.begin(now)
                    write_json(metadata_path, state.metadata)
            if state.phase == "recording":
                if now - state.started_at >= CLIP_SECONDS:
                    finish("duration_reached")
                    notice = ("片段已结束；现在可以改变状态。测试集请另换摆放／角度。"
                              if state.metadata["valid_example"] else "片段已结束，但帧数不足 40，样本无效；请重新采集。")
                elif state.frame_due(now):
                    if free_bytes(output) < MIN_FREE_BYTES:
                        finish("insufficient_disk_space")
                        notice = "空间不足，停止采集；未完成片段无效。"
                    else:
                        x, y, rw, rh = roi
                        writer.write(frame[y:y + rh, x:x + rw])
                        state.note_frame(now)
                        # Checkpoint metadata while recording; a crash keeps completed=false.
                        write_json(metadata_path, state.metadata)

            x, y, rw, rh = roi
            preview = (frame * .35).astype(np.uint8)
            preview[y:y + rh, x:x + rw] = frame[y:y + rh, x:x + rw]
            cv2.rectangle(preview, (x, y), (x + rw, y + rh), (40, 220, 70), 2)
            panel_width = max(1000, w)
            canvas = np.full((h + 400, panel_width, 3), 24, dtype=np.uint8)
            canvas[:h, :w] = preview
            im = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(im)
            progress = "待机（没有保存摄像头帧）"
            if state.phase == "countdown":
                progress = f"倒计时 {max(1, math.ceil(COUNTDOWN_SECONDS - (now - state.armed_at)))} 秒：保持所选状态"
            elif state.phase == "recording":
                progress = f"正在保存：{now - state.started_at:.1f}/8 秒；{state.metadata['frame_count']}/80 帧"
            lines = [f"A 类别 {args.class_a}  B 类别 {args.class_b} | {state.split} | 本次 {state.clips_started}/60 个片段",
                     f"{progress}；仅保存绿色工作框内图像（含手与积木），不上传。",
                     f"所选状态 {state.state}：{STATES[state.state][1]}",
                     "0 背景无积木   1 只有 A   2 只有 B   3 两块分离",
                     "4 未达到约定连接标准   5 达到约定连接标准   6 遮挡／不确定",
                     "先摆好所选状态，再按空格；保持状态并缓慢转动，改变状态前先停止片段。",
                     "空格：开始／提前停止（提前停止的片段无效）  Q：退出  R：选工作框  T：切换 train/test",
                     "数字、R、T 仅待机有效；训练／测试以整个片段分开，不随机拆分同一片段的帧。",
                     f"约定连接标准：{args.connection_rule}", notice]
            for index, line in enumerate(lines):
                draw.text((12, h + 8 + index * 38), line, font=font, fill=(240, 240, 240))
            cv2.imshow(title, cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                if state.phase != "idle":
                    finish("user_stopped_early")
                    notice = "提前停止；该片段无效。现在可以改变状态。"
                else:
                    try:
                        metadata = state.arm(time.monotonic(), free_bytes(output), (w, h), roi)
                    except ValueError as error:
                        notice = str(error)
                        continue
                    clip_dir = output / state.session_id / state.split / metadata["clip_id"]
                    clip_dir.mkdir(parents=True, exist_ok=False)
                    metadata_path = clip_dir / "metadata.json"
                    metadata.update({"camera_source": args.source, "camera_backend": actual_backend})
                    write_json(metadata_path, metadata)
                    notice = "请保持当前状态并缓慢转动；不要在录制中连接或拆开积木。"
            elif state.phase == "idle":
                if ord("0") <= key <= ord("6"):
                    state.select_state(key - ord("0"))
                    notice = "请先摆好所选状态，再按空格。"
                elif key in (ord("t"), ord("T")):
                    state.toggle_split()
                    notice = "已切换集合；请用新的独立片段，测试时改变摆放／角度。"
                elif key in (ord("r"), ord("R")):
                    notice = "拖动选择工作区域，回车确认；选框不会保存任何图像。"
                    print(notice)
                    selected = cv2.selectROI(title, frame, showCrosshair=True, fromCenter=False)
                    if selected[2] and selected[3]:
                        roi = normalize_roi(selected, w, h)
                    notice = "仅保存绿色框内的手与积木；先摆好状态，再按空格。"
    except KeyboardInterrupt:
        reason = "keyboard_interrupt"
    except Exception:
        if reason == "user_quit":
            reason = "runtime_error"
        raise
    finally:
        try:
            finish(reason)
        finally:
            if capture is not None:
                capture.release()
            cv2.destroyAllWindows()


def main(argv=None) -> None:
    cli = parser()
    args = cli.parse_args(argv)
    if not args.connection_rule.strip():
        cli.error("--connection-rule 不能为空：必须先定义约定连接标准")
    if args.source < 0:
        cli.error("--source 必须是非负摄像头编号")
    if not args.show:
        cli.error("不支持无界面采集：必须显示操作提示并由用户按空格启动")
    run(args)


if __name__ == "__main__":
    main()
