"""Train an 8-corner monocular pose model for the 20 known CAD bricks."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".codex/ultralytics"))

import torch
from ultralytics import YOLO


def main() -> None:
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/demo_monocular_pose_v1/yolo_pose/data.yaml")
    parser.add_argument("--weights", default="yolo11n-pose.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--name", default="monocular_pose_v1")
    parser.add_argument("--output-name", default="monocular_pose_best.pt")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--mosaic", type=float, default=0.0)
    parser.add_argument("--translate", type=float, default=0.0)
    parser.add_argument("--scale", type=float, default=0.0)
    parser.add_argument("--erasing", type=float, default=0.0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.epochs, args.imgsz, args.batch = 1, 320, 2
    data = Path(args.data)
    if not data.is_absolute():
        data = ROOT / data
    if not data.is_file():
        raise SystemExit(f"Pose dataset YAML not found: {data}")
    if args.device == "0" and not torch.cuda.is_available():
        raise SystemExit("CUDA device 0 requested but torch.cuda.is_available() is false")
    weights_path = Path(args.weights)
    local_weights = ROOT / weights_path if not weights_path.is_absolute() else weights_path
    model_source = str(local_weights) if local_weights.is_file() else args.weights
    model = YOLO(model_source)
    project = ROOT / "final_results" / "runs"
    project.mkdir(parents=True, exist_ok=True)
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=2,
        patience=args.patience,
        amp=args.device != "cpu",
        project=str(project),
        name=args.name,
        exist_ok=True,
        seed=20261127,
        deterministic=True,
        cache=False,
        fliplr=0.0,
        flipud=0.0,
        degrees=0.0,
        mosaic=args.mosaic,
        translate=args.translate,
        scale=args.scale,
        erasing=args.erasing,
        plots=True,
        save=True,
        verbose=False,
    )
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    if not best.is_file():
        best = save_dir / "weights" / "last.pt"
    destination_name = "monocular_pose_smoke.pt" if args.smoke else args.output_name
    destination = ROOT / "final_results" / destination_name
    if best.is_file():
        shutil.copy2(best, destination)
    report = {
        "source_weights": model_source,
        "output_weights": str(destination) if destination.is_file() else None,
        "data": str(data),
        "device": args.device,
        "epochs_requested": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "save_dir": str(save_dir),
    }
    (save_dir / "run_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
