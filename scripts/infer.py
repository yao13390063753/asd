"""Image/video/webcam instance segmentation with person rejection and temporal stabilization."""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".codex/ultralytics"))
import cv2
import numpy as np
from ultralytics import YOLO


def color_name(frame: np.ndarray, mask: np.ndarray) -> str:
    pixels = frame[mask.astype(bool)]
    if len(pixels) < 20:
        return "unknown"
    hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h, s, v = np.median(hsv, axis=0)
    if v < 55:
        return "black"
    if s < 38:
        return "white" if v > 175 else "gray"
    if h < 8 or h >= 172:
        return "red"
    if h < 22:
        return "orange"
    if h < 35:
        return "yellow"
    if h < 85:
        return "green"
    if h < 130:
        return "blue"
    return "purple"


@dataclass
class Detection:
    box: np.ndarray
    mask: np.ndarray
    class_id: int
    confidence: float
    color: str
    track_id: int = 0
    misses: int = 0


@dataclass
class Track(Detection):
    candidate_class: int = -1
    candidate_hits: int = 0
    hits: int = 1


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1.0)


class TemporalTracker:
    """Greedy IoU tracker with confirmation, class hysteresis and short miss grace."""

    def __init__(self, max_missed: int = 5, confirm_hits: int = 2, class_switch_hits: int = 5):
        self.max_missed = max_missed
        self.confirm_hits = confirm_hits
        self.class_switch_hits = class_switch_hits
        self.next_id = 1
        self.tracks: list[Track] = []

    def update(self, detections: list[Detection]) -> list[Track]:
        pairs = []
        for ti, track in enumerate(self.tracks):
            for di, detection in enumerate(detections):
                overlap = iou_xyxy(track.box, detection.box)
                if overlap >= 0.12:
                    pairs.append((overlap, ti, di))
        pairs.sort(reverse=True)
        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        matched: dict[int, int] = {}
        for overlap, ti, di in pairs:
            if ti not in used_tracks and di not in used_detections:
                used_tracks.add(ti)
                used_detections.add(di)
                matched[ti] = di

        for ti, track in enumerate(self.tracks):
            if ti not in matched:
                track.misses += 1
                continue
            det = detections[matched[ti]]
            track.box = 0.35 * track.box + 0.65 * det.box
            track.mask = det.mask
            track.hits += 1
            track.misses = 0
            track.color = det.color
            if det.class_id == track.class_id:
                track.confidence = 0.65 * track.confidence + 0.35 * det.confidence
                track.candidate_class = -1
                track.candidate_hits = 0
            else:
                if det.class_id == track.candidate_class:
                    track.candidate_hits += 1
                else:
                    track.candidate_class = det.class_id
                    track.candidate_hits = 1
                if track.candidate_hits >= self.class_switch_hits and det.confidence >= 0.55:
                    track.class_id = det.class_id
                    track.confidence = det.confidence
                    track.candidate_class = -1
                    track.candidate_hits = 0

        for di, det in enumerate(detections):
            if di in used_detections:
                continue
            self.tracks.append(Track(box=det.box, mask=det.mask, class_id=det.class_id,
                                     confidence=det.confidence, color=det.color,
                                     track_id=self.next_id))
            self.next_id += 1

        self.tracks = [t for t in self.tracks if t.misses <= self.max_missed]
        return [t for t in self.tracks if t.hits >= self.confirm_hits and t.misses <= 3]


def person_mask_for_frame(model: YOLO | None, frame: np.ndarray, device: str | None,
                          filter_mode: str = "gentle") -> np.ndarray | None:
    if model is None:
        return None
    person = model.predict(frame, classes=[0], conf=0.35, imgsz=640, device=device, verbose=False)[0]
    if person.masks is not None:
        masks = person.masks.data.detach().cpu().numpy()
        union = np.zeros(frame.shape[:2], dtype=np.uint8)
        for mask in masks:
            resized = cv2.resize(mask.astype(np.uint8), (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
            union |= resized
        if union.any():
            # The original experimental filter padded aggressively; gentle mode avoids
            # erasing a brick held in front of a person.
            kernel = 11 if filter_mode == "strict" else 3
            return cv2.dilate(union, np.ones((kernel, kernel), np.uint8), iterations=1)
    return None


def extract_detections(pred, frame: np.ndarray, person_mask: np.ndarray | None,
                       person_overlap_threshold: float = 0.80,
                       person_filter_mode: str = "gentle") -> list[Detection]:
    if pred.masks is None or pred.boxes is None:
        return []
    masks = pred.masks.data.detach().cpu().numpy()
    boxes = pred.boxes.xyxy.detach().cpu().numpy()
    classes = pred.boxes.cls.detach().cpu().numpy().astype(int)
    confidences = pred.boxes.conf.detach().cpu().numpy()
    detections = []
    for mask, box, class_id, confidence in zip(masks, boxes, classes, confidences):
        resized = cv2.resize(mask.astype(np.uint8), (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
        if person_mask is not None:
            original_area = int(resized.sum())
            if original_area == 0:
                continue
            overlap = int(np.logical_and(resized > 0, person_mask > 0).sum()) / original_area
            if person_filter_mode == "strict":
                # Reproduce the first experimental variant for A/B comparison.
                if overlap > 0.15:
                    resized = resized & (person_mask == 0).astype(np.uint8)
                    if int(resized.sum()) / original_area < 0.28:
                        continue
            elif overlap >= person_overlap_threshold:
                # Gentle mode rejects only near-total overlap and keeps the full brick mask.
                continue
        if int(resized.sum()) < 80:
            continue
        detections.append(Detection(box=box.astype(np.float32), mask=resized,
                                    class_id=int(class_id), confidence=float(confidence),
                                    color=color_name(frame, resized)))
    return detections


def class_color(class_id: int) -> tuple[int, int, int]:
    hsv = np.uint8([[[int(class_id * 179 / 20), 210, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(v) for v in bgr)


def render(frame: np.ndarray, detections: list[Detection], names: dict[int, str], tracked: bool) -> np.ndarray:
    canvas = frame.copy()
    for det in detections:
        tint = class_color(det.class_id)
        opacity = 0.34 if det.misses == 0 else max(0.12, 0.34 * (1.0 - det.misses / 4.0))
        mask = det.mask.astype(bool)
        canvas[mask] = (canvas[mask].astype(np.float32) * (1.0 - opacity) +
                        np.asarray(tint, dtype=np.float32) * opacity).astype(np.uint8)
        contours, _ = cv2.findContours(det.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, tint, 2, cv2.LINE_AA)
        x1, y1, x2, y2 = np.clip(det.box.astype(int),
                                 [0, 0, 0, 0], [frame.shape[1] - 1, frame.shape[0] - 1,
                                               frame.shape[1] - 1, frame.shape[0] - 1])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), tint, 2, cv2.LINE_AA)
        title = f"ID{det.track_id:02d} {names[det.class_id]}" if tracked else names[det.class_id]
        if det.misses:
            title += " held"
        detail = f"{det.confidence:.2f} {det.color}"
        font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1
        for line_no, caption in enumerate((title, detail)):
            (tw, th), _ = cv2.getTextSize(caption, font, scale, thick)
            tx = max(0, min(x1, frame.shape[1] - tw - 6))
            ty = max(th + 6, y1 - 7 + line_no * (th + 5))
            if ty > frame.shape[0] - 2:
                ty = min(frame.shape[0] - 2, y2 + th + 5 + line_no * (th + 5))
            cv2.rectangle(canvas, (tx, ty - th - 4), (tx + tw + 6, ty + 3), (25, 25, 25), -1)
            cv2.putText(canvas, caption, (tx + 3, ty), font, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="final_results/best.pt")
    ap.add_argument("--source", default="0", help="image/video path or camera index")
    ap.add_argument("--output", default="final_results/predictions")
    ap.add_argument("--conf", type=float, default=0.35, help="detection confidence threshold")
    ap.add_argument("--person-overlap", type=float, default=0.80,
                    help="reject a candidate only when this fraction overlaps the person mask")
    ap.add_argument("--device", default=None)
    ap.add_argument("--person-weights", default="downloads/pretrained/yolo11n-seg.pt")
    ap.add_argument("--person-filter", action="store_true", help="opt in to COCO person-mask rejection")
    ap.add_argument("--person-filter-mode", choices=("strict", "gentle"), default="gentle",
                    help="strict reproduces the first aggressive filter; gentle preserves brick masks")
    ap.add_argument("--temporal", action="store_true", help="opt in to temporal track/class stabilization")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = ROOT / weights
    model = YOLO(str(weights))
    try:
        camera_index = int(args.source)
        source: str | int = camera_index
    except ValueError:
        source = args.source
    source_path = Path(args.source)
    if isinstance(source, str) and not source_path.is_absolute():
        source_path = ROOT / source_path
    image_input = isinstance(source, str) and source_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    camera = isinstance(source, int)
    cap = None
    still = None
    if image_input:
        still = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if still is None:
            raise SystemExit(f"Could not read image: {source_path}")
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise SystemExit(f"Could not open input: {source}")

    person_model = None
    person_path = Path(args.person_weights)
    if not person_path.is_absolute():
        person_path = ROOT / person_path
    if args.person_filter:
        if person_path.is_file():
            person_model = YOLO(str(person_path))
            if "person" not in person_model.names.values():
                raise SystemExit(f"Person filter weights do not include a person class: {person_path}")
        else:
            print(f"WARNING person filter unavailable; missing weights: {person_path}")

    tracker = TemporalTracker()
    writer = None
    frame_no = 0
    try:
        while True:
            if image_input:
                if frame_no:
                    break
                frame = still
            else:
                ok, frame = cap.read()
                if not ok:
                    break
            people = person_mask_for_frame(person_model, frame, args.device, args.person_filter_mode)
            pred = model.predict(frame, conf=args.conf, device=args.device, verbose=False)[0]
            detections = extract_detections(pred, frame, people, args.person_overlap,
                                            args.person_filter_mode)
            if image_input or not args.temporal:
                canvas = render(frame, detections, pred.names, tracked=False)
            else:
                visible = tracker.update(detections)
                canvas = render(frame, visible, pred.names, tracked=True)
            if camera:
                if args.show:
                    cv2.imshow("ASD Brick Recognition - q to quit", canvas)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            elif image_input:
                cv2.imwrite(str(output / f"{source_path.stem}_pred.jpg"), canvas)
            elif writer is None:
                h, w = canvas.shape[:2]
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                writer = cv2.VideoWriter(str(output / "prediction.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if writer is not None:
                writer.write(canvas)
            if not camera and not image_input:
                cv2.imwrite(str(output / f"frame_{frame_no:05d}.jpg"), canvas)
            frame_no += 1
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    print(f"processed_frames={frame_no} output={output}")


if __name__ == "__main__":
    main()
