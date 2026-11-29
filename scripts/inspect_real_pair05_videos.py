"""Read-only CPU video audit; private outputs stay outside source files.

Decode counts, timestamps, bounded sample frames, scene-change candidates and
cross-video similarity support human review. This script never runs a model,
assigns a dataset split, changes source videos, or publishes any media.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def perceptual_hash(gray: np.ndarray) -> int:
    spectrum = cv2.dct(cv2.resize(gray, (32, 32)).astype(np.float32))[:8, :8].ravel()
    bits = spectrum > np.median(spectrum[1:])
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def stamp(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{seconds % 60:06.3f}"


def contact_sheet(samples: list[dict], output: Path, label: str) -> None:
    cell_w, image_h, title_h = 240, 427, 43
    sheet = np.full((4 * (image_h + title_h), 4 * cell_w, 3), 24, np.uint8)
    for index, sample in enumerate(samples):
        image = cv2.imread(sample["path"])
        ratio = min(cell_w / image.shape[1], image_h / image.shape[0])
        resized = cv2.resize(image, (round(image.shape[1] * ratio), round(image.shape[0] * ratio)), interpolation=cv2.INTER_AREA)
        column, row = index % 4, index // 4
        x, y = column * cell_w, row * (image_h + title_h)
        cv2.putText(sheet, f"{label}  {stamp(sample['timestamp_s'])}", (x + 7, y + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, .43, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(sheet, f"frame {sample['frame_index']}", (x + 7, y + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, .40, (90, 210, 250), 1, cv2.LINE_AA)
        dx, dy = (cell_w - resized.shape[1]) // 2, (image_h - resized.shape[0]) // 2
        sheet[y + title_h + dy:y + title_h + dy + resized.shape[0], x + dx:x + dx + resized.shape[1]] = resized
    cv2.imwrite(str(output), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])


def audit_video(source: Path, output: Path, index: int, samples: int) -> tuple[dict, list]:
    source = source.resolve(strict=True)
    before = source.stat()
    cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG,
                           [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
    if not cap.isOpened():
        raise RuntimeError(f"Could not read video: {source}")
    label = f"video_{index:02d}"
    directory = output / label
    frames_dir = directory / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    reported = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    if fps <= 0 or reported <= 0:
        cap.release()
        raise ValueError("Positive video FPS/frame count required for bounded representative sampling")
    selected = set(np.rint(np.linspace(0, reported - 1, min(samples, reported))).astype(int).tolist())
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    metadata = {"label": label, "source_path": str(source), "file_bytes": before.st_size,
                "source_sha256": file_hash(source), "reported_fps": fps,
                "reported_frame_count": reported, "reported_duration_s": reported / fps,
                "reported_width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "reported_height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "orientation_metadata_degrees": cap.get(cv2.CAP_PROP_ORIENTATION_META),
                "automatic_orientation": bool(cap.get(cv2.CAP_PROP_ORIENTATION_AUTO)),
                "fourcc": "".join(chr((fourcc >> (8 * i)) & 255) for i in range(4)),
                "decoder": "OpenCV FFmpeg CPU; hardware acceleration explicitly disabled",
                "model_inference": False, "split_assigned": None}
    records, signatures, transitions = [], [], []
    previous_gray = previous_histogram = None
    near_static, decoded, previous_time = 0, 0, -1.
    timestamp_fallbacks = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            current_time = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000
            if current_time <= previous_time:
                current_time = decoded / fps
                timestamp_fallbacks += 1
            gray = cv2.cvtColor(cv2.resize(frame, (64, 114), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            histogram = cv2.calcHist([gray], [0], None, [32], [0, 256]).ravel()
            histogram /= max(1, histogram.sum())
            phash = perceptual_hash(gray)
            signatures.append((current_time, phash, gray))
            if previous_gray is not None:
                mae = float(np.abs(gray.astype(np.int16) - previous_gray).mean())
                histogram_l1 = float(np.abs(histogram - previous_histogram).sum())
                near_static += mae < .5
                transitions.append({"frame_index": decoded, "timestamp_s": current_time,
                                    "gray_mae_0_255": mae, "histogram_l1_0_2": histogram_l1})
            if decoded in selected:
                path = frames_dir / f"frame_{decoded:06d}_t{current_time:07.3f}.jpg"
                if path.exists():
                    raise FileExistsError(f"Refusing to replace extracted frame: {path}")
                cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
                records.append({"frame_index": decoded, "timestamp_s": current_time,
                                "nominal_timestamp_s": decoded / fps, "path": str(path.resolve()),
                                "decoded_width": frame.shape[1], "decoded_height": frame.shape[0]})
            previous_gray, previous_histogram, previous_time = gray, histogram, current_time
            decoded += 1
    finally:
        cap.release()
    after = source.stat()
    sheet_path = output / f"{label}_contactsheet.jpg"
    contact_sheet(records, sheet_path, label)
    print(json.dumps({"contact_sheet": str(sheet_path.resolve()), "sample_directory": str(frames_dir.resolve()),
                      "sample_count": len(records), "decoded_frames": decoded}), flush=True)
    values = np.asarray([item["gray_mae_0_255"] for item in transitions])
    metadata.update(decoded_frame_count=decoded, frame_count_matches_container=decoded == reported,
                    last_decoded_timestamp_s=previous_time, decoded_duration_estimate_s=previous_time + 1 / fps,
                    timestamp_fallbacks=timestamp_fallbacks, samples=records, contact_sheet=str(sheet_path.resolve()),
                    source_stat_unchanged=(before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns),
                    adjacent_near_static_frames=near_static,
                    adjacent_gray_mae={"median": float(np.median(values)), "p95": float(np.percentile(values, 95)), "max": float(values.max())},
                    strongest_visual_transitions=sorted(transitions, key=lambda item: item["gray_mae_0_255"], reverse=True)[:12],
                    candidate_cuts=[item for item in transitions if item["gray_mae_0_255"] > 25 and item["histogram_l1_0_2"] > .5],
                    cut_caveat="Abrupt motion/hand covering lens can also trigger these candidates; human review required",
                    orientation_and_overlay_review="Contact-sheet review required; no OCR or model inference used")
    (directory / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata, signatures


def cross_video_similarity(left: list, right: list) -> dict:
    """Compare all decoded thumbnails; hashes shortlist candidates, MAE verifies."""
    matches = []
    for left_index, (left_time, left_hash, left_gray) in enumerate(left):
        candidates = [(left_hash ^ signature[1]).bit_count() for signature in right]
        shortlist = np.argsort(candidates)[:4]
        nearest = []
        for right_index in shortlist:
            right_time, _, right_gray = right[int(right_index)]
            mae = float(np.abs(left_gray.astype(np.int16) - right_gray.astype(np.int16)).mean())
            nearest.append((mae, int(right_index), right_time, candidates[int(right_index)]))
        mae, right_index, right_time, hamming = min(nearest)
        matches.append({"left_frame": left_index, "right_frame": right_index, "left_timestamp_s": left_time,
                        "right_timestamp_s": right_time, "phash_hamming_0_64": hamming,
                        "thumbnail_gray_mae_0_255": mae, "offset_s": right_time - left_time})
    strong = [item for item in matches if item["phash_hamming_0_64"] <= 4 and item["thumbnail_gray_mae_0_255"] <= 4]
    return {"method": "64-bit DCT perceptual hash shortlist then 64x114 gray thumbnail MAE",
            "strong_match_thresholds": {"phash_hamming_max": 4, "gray_mae_max": 4},
            "left_frames_compared": len(left), "right_frames_available": len(right),
            "strong_near_duplicate_matches": len(strong), "strong_left_fraction": len(strong) / max(1, len(left)),
            "strong_offset_median_s": float(np.median([item["offset_s"] for item in strong])) if strong else None,
            "strong_offset_p10_p90_s": np.percentile([item["offset_s"] for item in strong], [10, 90]).tolist() if strong else None,
            "closest_pairs": sorted(matches, key=lambda item: item["thumbnail_gray_mae_0_255"])[:20],
            "interpretation": "Similarity is a leakage warning, not proof of shared source; no dataset split assigned"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--output", type=Path, default=ROOT / "final_results/real_pair05_v1/audit")
    args = parser.parse_args()
    if not 1 <= args.samples <= 16:
        parser.error("Export between 1 and 16 sample frames per video")
    cv2.setNumThreads(2)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata, signatures = [], []
    for index, video in enumerate(args.videos, start=1):
        item, hashes = audit_video(video, output, index, args.samples)
        metadata.append(item)
        signatures.append(hashes)
    similarities = []
    for left in range(len(signatures)):
        for right in range(left + 1, len(signatures)):
            similarities.append({"left_video": metadata[left]["label"], "right_video": metadata[right]["label"],
                                 **cross_video_similarity(signatures[left], signatures[right])})
    report = {"source_access": "read_only", "model_inference": False, "automatic_split_assignment": False,
              "privacy": "Private user footage; do not commit or publish these audit outputs",
              "videos": metadata, "cross_video_similarity": similarities}
    (output / "audit_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"audit_summary": str(output / "audit_summary.json"),
                      "decoded_counts": [item["decoded_frame_count"] for item in metadata],
                      "strong_cross_video_matches": [item["strong_near_duplicate_matches"] for item in similarities]}), flush=True)


if __name__ == "__main__":
    main()
