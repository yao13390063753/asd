"""Evaluate a trained checkpoint on the synthetic holdout and save per-class metrics."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".codex/ultralytics"))
import torch
import yaml
from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="final_results/best.pt")
    ap.add_argument("--data", default="data/demo_v1/yolo/data.yaml")
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--name", default="evaluation_v1")
    args = ap.parse_args()
    weights = Path(args.weights); data = Path(args.data)
    if not weights.is_absolute(): weights = ROOT / weights
    if not data.is_absolute(): data = ROOT / data
    model = YOLO(str(weights))
    metrics = model.val(data=str(data), imgsz=640, batch=8, device=args.device, plots=True,
                        project=str(ROOT / "final_results/runs"), name=args.name, exist_ok=True)
    cfg = yaml.safe_load(data.read_text(encoding="utf-8"))
    classes = cfg["names"]
    out = ROOT / "final_results" / f"{args.name}_per_class.csv"
    fields = ["class_id", "class_name", "box_precision", "box_recall", "box_map50", "box_map50_95",
              "mask_precision", "mask_recall", "mask_map50", "mask_map50_95"]
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        box, mask = metrics.box, metrics.seg
        for row, class_id in enumerate(box.ap_class_index):
            cid = int(class_id)
            writer.writerow({"class_id": cid, "class_name": classes.get(cid, classes.get(str(cid), str(cid))),
                             "box_precision": float(box.p[row]), "box_recall": float(box.r[row]),
                             "box_map50": float(box.ap50[row]), "box_map50_95": float(box.ap[row]),
                             "mask_precision": float(mask.p[row]), "mask_recall": float(mask.r[row]),
                             "mask_map50": float(mask.ap50[row]), "mask_map50_95": float(mask.ap[row])})
    print(f"Box mAP50={metrics.box.map50:.4f} mAP50-95={metrics.box.map:.4f}; Mask mAP50={metrics.seg.map50:.4f} mAP50-95={metrics.seg.map:.4f}")
    print(f"per_class={out}")


if __name__ == "__main__":
    main()
