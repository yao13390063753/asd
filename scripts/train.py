"""Train the YOLO11n segmentation baseline and retain its reproducible artifacts."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".codex/ultralytics"))
import torch
import yaml
from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/demo_v1/yolo/data.yaml")
    ap.add_argument("--weights", default="downloads/pretrained/yolo11n-seg.pt")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--name", default="demo_v1")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.imgsz, args.batch = 1, 320, 2
    data = (ROOT / args.data).resolve()
    if not data.is_file():
        raise SystemExit(f"Dataset yaml not found: {data}")
    if args.device == "0" and not torch.cuda.is_available():
        raise SystemExit("CUDA device 0 requested but torch.cuda.is_available() is false")
    if torch.cuda.is_available():
        print(f"GPU={torch.cuda.get_device_name(0)} VRAM={torch.cuda.get_device_properties(0).total_memory/1024**3:.1f}GiB")
        torch.cuda.reset_peak_memory_stats()
    else:
        print("device=CPU; smoke runs only")
    project = ROOT / "final_results/runs"
    project.mkdir(parents=True, exist_ok=True)
    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = (ROOT / weights).resolve()
    model = YOLO(str(weights))
    model.train(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                         device=args.device, workers=2, patience=6, amp=args.device != "cpu",
                         project=str(project), name=args.name, exist_ok=True, seed=20261127,
                         deterministic=True, cache=False, close_mosaic=3, plots=True, save=True,
                         save_period=2 if not args.smoke else -1, verbose=False)
    save_dir = Path(model.trainer.save_dir)
    weight = save_dir / "weights/best.pt"
    if not weight.is_file():
        weight = save_dir / "weights/last.pt"
    if weight.is_file():
        (ROOT / "final_results").mkdir(exist_ok=True)
        shutil.copy2(weight, ROOT / "final_results/best.pt")
    report = {"weights": str(weight), "device": args.device, "epochs_requested": args.epochs,
              "imgsz": args.imgsz, "batch": args.batch, "save_dir": str(save_dir),
              "cuda_peak_gib": torch.cuda.max_memory_allocated()/1024**3 if torch.cuda.is_available() else None}
    (save_dir / "run_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
