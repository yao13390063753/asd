"""Calibrate a webcam with a printed chessboard for metric monocular PnP."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]


def object_points(cols: int, rows: int, square_m: float) -> np.ndarray:
    points = np.zeros((rows * cols, 3), dtype=np.float32)
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    points[:, :2] *= square_m
    return points


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=int, default=0)
    parser.add_argument("--cols", type=int, default=9, help="inner corners per row")
    parser.add_argument("--rows", type=int, default=6, help="inner corners per column")
    parser.add_argument("--square-mm", type=float, default=20.0)
    parser.add_argument("--target", type=int, default=20, help="recommended accepted views")
    parser.add_argument("--output", default="configs/camera_calibration.yaml")
    args = parser.parse_args()
    if args.cols < 3 or args.rows < 3 or args.square_mm <= 0:
        raise SystemExit("Invalid chessboard geometry")
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    capture = cv2.VideoCapture(args.source)
    if not capture.isOpened():
        raise SystemExit(f"Could not open camera {args.source}")
    object_template = object_points(args.cols, args.rows, args.square_mm / 1000.0)
    object_sets: list[np.ndarray] = []
    image_sets: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None
    print("Show the full chessboard at different angles. SPACE accepts a detected view; Q calibrates/exits.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            image_size = (gray.shape[1], gray.shape[0])
            found, corners = cv2.findChessboardCorners(
                gray, (args.cols, args.rows),
                cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
            )
            refined = None
            if found:
                refined = cv2.cornerSubPix(
                    gray, corners, (11, 11), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
                )
                cv2.drawChessboardCorners(frame, (args.cols, args.rows), refined, True)
            status = f"accepted {len(image_sets)}/{args.target} | SPACE capture | Q finish"
            cv2.putText(frame, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (40, 220, 40) if found else (40, 40, 230), 2, cv2.LINE_AA)
            cv2.imshow("ASD Webcam Calibration", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and refined is not None:
                object_sets.append(object_template.copy())
                image_sets.append(refined.copy())
                print(f"accepted_view={len(image_sets)}")
            elif key in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
    if image_size is None or len(image_sets) < 8:
        raise SystemExit(f"Need at least 8 accepted views; got {len(image_sets)}")
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(
        object_sets, image_sets, image_size, None, None
    )
    config = {
        "schema_version": "1.0",
        "camera_index": args.source,
        "image_width": image_size[0],
        "image_height": image_size[1],
        "camera_matrix": [[float(x) for x in row] for row in matrix],
        "distortion_coefficients": [float(x) for x in distortion.reshape(-1)],
        "rms_reprojection_error_px": float(rms),
        "chessboard": {
            "inner_corners_cols": args.cols,
            "inner_corners_rows": args.rows,
            "square_size_mm": args.square_mm,
            "accepted_views": len(image_sets),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"calibration={output}")
    print(f"rms_reprojection_error_px={rms:.4f}")


if __name__ == "__main__":
    main()
