"""Actual predict-mode, fixed-threshold mask matching on the80-image validation split."""
import os
from pathlib import Path
import json
import time
import zipfile
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "final_results/pair05_finetune"
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_CONFIG_DIR"] = str(OUTPUT / "ultralytics_config")
import cv2
import numpy as np
import torch
from ultralytics import YOLO


def scores(count):
    tp, fp, fn = (count[key] for key in ("tp", "fp", "fn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return dict(count, precision=precision, recall=recall,
                f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0)


def evaluate(weights, sources, truths):
    model = YOLO(str(weights), task="segment")
    totals = {4: Counter(tp=0, fp=0, fn=0), 5: Counter(tp=0, fp=0, fn=0)}
    examples = []
    started = time.perf_counter()
    for offset in range(0, len(sources), 8):
        group = sources[offset:offset + 8]
        paths = [str(ROOT / "data/pair05_finetune/images/val" / (row["stem"] + ".png")) for row in group]
        outputs = model.predict(source=paths, conf=.35, iou=.7, classes=[4, 5], retina_masks=True,
                                imgsz=640, device="0", verbose=False, max_det=100, batch=8)
        for source, result in zip(group, outputs):
            classes = result.boxes.cls.cpu().numpy().astype(int).tolist() if result.boxes is not None else []
            confidences = result.boxes.conf.cpu().numpy().tolist() if result.boxes is not None else []
            predicted_masks = result.masks.data.cpu().numpy() > .5 if result.masks is not None else []
            ground_truth = truths[source["stem"]]
            counts = {}
            matches = []
            for cls in (4, 5):
                predictions = [i for i, value in enumerate(classes) if value == cls]
                truth_indices = [i for i, value in enumerate(ground_truth) if value[0] == cls]
                pairs = []
                for pred in predictions:
                    if pred >= len(predicted_masks):
                        continue
                    pm = predicted_masks[pred]
                    for gt in truth_indices:
                        gm = ground_truth[gt][1]
                        if pm.shape != gm.shape:
                            raise ValueError("Retina mask/source coordinates differ")
                        intersection = int(np.count_nonzero(pm & gm))
                        union = int(np.count_nonzero(pm | gm))
                        overlap = intersection / union if union else 0.0
                        if overlap >= .5:
                            pairs.append((overlap, pred, gt))
                used_pred, used_gt = set(), set()
                for overlap, pred, gt in sorted(pairs, reverse=True):
                    if pred in used_pred or gt in used_gt:
                        continue
                    used_pred.add(pred)
                    used_gt.add(gt)
                    matches.append({"class_1based": cls + 1, "prediction_index": pred,
                                    "gt_index": gt, "mask_iou": overlap})
                count = Counter(tp=len(used_pred), fp=len(predictions) - len(used_pred), fn=len(truth_indices) - len(used_gt))
                totals[cls].update(count)
                counts[str(cls + 1)] = dict(count)
            examples.append({"stem": source["stem"], "predicted_classes_1based": [value + 1 for value in classes],
                             "confidences": confidences, "per_class": counts, "matches": matches})
    report = {"weights": str(weights), "elapsed_s": time.perf_counter() - started,
              "per_class_1based": {str(cls + 1): scores(count) for cls, count in totals.items()},
              "overall": scores(totals[4] + totals[5]), "examples": examples}
    del model
    torch.cuda.empty_cache()
    return report


def main():
    sources_file = ROOT / "data/pair05_finetune/sources.json"
    data = json.loads(sources_file.read_text(encoding="utf-8"))
    sources = [row for row in data["sources"] if row["split"] == "val"]
    assert len(sources) == 80
    truths = {}
    with zipfile.ZipFile(data["archive"]) as archive:
        for row in sources:
            metadata = json.loads(archive.read(row["metadata_archive_entry"]))
            mask = cv2.imdecode(np.frombuffer(archive.read(row["mask_archive_entry"]), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            truths[row["stem"]] = [(int(item["class_id"]), mask == int(item["mask_id"]))
                                    for item in metadata["instances"] if item["class_id"] in (4, 5)]
    candidate = OUTPUT / "train/weights/best.pt"
    report = {"validation_images": len(sources), "confidence_threshold": .35, "nms_iou": .7,
              "matching_mask_iou_threshold": .5, "classes_filter_0based": [4, 5],
              "mode": "YOLO.predict normal best-class NMS, retina_masks=True, no rotations",
              "matching": "Within each image/class, greedy descending maskIoU one-to-one matching; wrong classes cannot match; unmatched predictions FP and targets FN.",
              "ground_truth": "Original archive instance-ID masks, not polygon reconstructions; only classIDs4/5 are targets.",
              "baseline": evaluate(ROOT / "final_results/best.pt", sources, truths),
              "candidate": evaluate(candidate, sources, truths),
              "limitations": ["Synthetic-only80-image selection validation; not real-camera accuracy.",
                              "Six fixed probe images absent from both training and this validation.",
                              "Baseline pretraining exposure to these scenes is unknown."]}
    (OUTPUT / "operating_point_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({name: {key:report[name][key] for key in ("elapsed_s", "per_class_1based", "overall")}
                      for name in ("baseline", "candidate")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
