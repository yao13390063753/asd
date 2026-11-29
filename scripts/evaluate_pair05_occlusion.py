"""Fixed-operating-point validation, frozen model selection, then untouched test evaluation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/pair05_occlusion_v1"
OUTPUT = ROOT / "final_results/pair05_occlusion"
BASELINE = ROOT / "final_results/pair05_best.pt"
CONFIDENCE = .35
MASK_IOU = .5
MIN_VISIBLE_PIXELS = 24


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup_offline():
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(OUTPUT / "training_config/ultralytics")


def sources(dataset=DATA):
    value = json.loads((dataset / "sources.json").read_text(encoding="utf-8"))
    rows = value if isinstance(value, list) else value.get("sources", value.get("samples", value.get("examples")))
    if not isinstance(rows, list):
        raise ValueError("sources.json requires a source/sample list")
    return rows


def source_path(row, dataset, kind):
    aliases = {"image": ("image", "image_path"), "mask": ("mask", "mask_path", "visible_mask"),
               "meta": ("meta", "meta_path", "metadata_path")}
    for key in aliases[kind]:
        if row.get(key):
            path = Path(row[key])
            return path if path.is_absolute() else dataset / path
    suffix, directory = (".json", "meta") if kind == "meta" else (".png", "images" if kind == "image" else "masks")
    return dataset / directory / row["split"] / (row["stem"] + suffix)


def visibility_band(fraction):
    return "low_occlusion" if fraction >= .85 else "moderate_occlusion" if fraction >= .5 else "heavy_occlusion" if fraction >= .15 else "extreme_occlusion"


def scores(count):
    tp, fp, fn = (int(count[key]) for key in ("tp", "fp", "fn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def match_masks(classes, masks, targets):
    """Classwise, one-to-one greedy descending IoU; accepts predictions only as observations."""
    import numpy as np
    counts, matches = {}, []
    for cls in (4, 5):
        predicted = [i for i, value in enumerate(classes) if value == cls]
        actual = [i for i, item in enumerate(targets) if item["class_id"] == cls]
        pairs = []
        for pred in predicted:
            if pred >= len(masks):
                continue
            for gt in actual:
                pm, gm = masks[pred], targets[gt]["mask"]
                if pm.shape != gm.shape:
                    raise ValueError("Prediction and visible GT masks use different image coordinates")
                union = int(np.count_nonzero(pm | gm))
                overlap = int(np.count_nonzero(pm & gm)) / union if union else 0.0
                if overlap >= MASK_IOU:
                    pairs.append((overlap, pred, gt))
        used_pred, used_gt = set(), set()
        for overlap, pred, gt in sorted(pairs, reverse=True):
            if pred not in used_pred and gt not in used_gt:
                used_pred.add(pred)
                used_gt.add(gt)
                matches.append({"class_id": cls, "prediction_index": pred, "gt_index": gt, "mask_iou": overlap})
        counts[cls] = Counter(tp=len(used_gt), fp=len(predicted) - len(used_pred), fn=len(actual) - len(used_gt))
    return counts, matches


def load_occlusion_split(dataset, split):
    """Load only the requested split's pixels/metadata; never preload test during validation."""
    import cv2
    import numpy as np
    records = []
    for row in sources(dataset):
        if row["split"] != split:
            continue
        metadata = json.loads(source_path(row, dataset, "meta").read_text(encoding="utf-8"))
        mask = cv2.imread(str(source_path(row, dataset, "mask")), cv2.IMREAD_UNCHANGED)
        if mask is None or mask.ndim != 2:
            raise ValueError("Missing/invalid true visible instance mask")
        targets, invisible, tiny, fractions = [], 0, 0, []
        for instance in metadata.get("instances", []):
            cls = int(instance["class_id"])
            if cls not in (4, 5):
                continue
            visible = mask == int(instance["mask_id"])
            pixels = int(np.count_nonzero(visible))
            fraction = float(instance.get("visible_fraction", 1.0))
            if not 0 <= fraction <= 1:
                raise ValueError("Invalid visible_fraction")
            fractions.append(fraction)
            if pixels == 0:
                invisible += 1
                continue
            if pixels < MIN_VISIBLE_PIXELS:
                tiny += 1
                continue
            targets.append({"class_id": cls, "mask": visible, "visible_fraction": fraction,
                            "band": visibility_band(fraction)})
        state = metadata.get("state", row.get("state", "unknown"))
        hand_only = bool(metadata.get("hand_only", row.get("hand_only", state == "hand_only")))
        records.append({"stem": row["stem"], "image": str(source_path(row, dataset, "image")), "targets": targets,
                        "state": state, "hand_only": hand_only, "invisible_targets_excluded": invisible,
                        "tiny_targets_excluded": tiny,
                        "frame_band": visibility_band(min(fractions)) if fractions else "no_visible_target"})
    if not records:
        raise ValueError("No records in requested split " + split)
    return records


def load_old_validation():
    import cv2
    import numpy as np
    old = ROOT / "data/pair05_finetune"
    manifest = json.loads((old / "sources.json").read_text(encoding="utf-8"))
    records = []
    validation = [row for row in manifest["sources"] if row["split"] == "val"]
    raw = old / "validation_raw"
    needs_archive = any(not (raw / directory / (row["stem"] + suffix)).is_file()
                        for row in validation for directory, suffix in (("meta", ".json"), ("masks", ".png")))
    context = zipfile.ZipFile(manifest["archive"]) if needs_archive else nullcontext(None)
    with context as archive:
        for row in validation:
            metadata_path = raw / "meta" / (row["stem"] + ".json")
            mask_path = raw / "masks" / (row["stem"] + ".png")
            metadata_bytes = metadata_path.read_bytes() if metadata_path.is_file() else archive.read(row["metadata_archive_entry"])
            mask_bytes = mask_path.read_bytes() if mask_path.is_file() else archive.read(row["mask_archive_entry"])
            metadata = json.loads(metadata_bytes)
            mask = cv2.imdecode(np.frombuffer(mask_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            targets = [{"class_id": int(i["class_id"]), "mask": mask == int(i["mask_id"]),
                        "visible_fraction": 1.0, "band": "not_measured"}
                       for i in metadata["instances"] if int(i["class_id"]) in (4, 5) and np.any(mask == int(i["mask_id"]))]
            records.append({"stem": row["stem"], "image": str(old / "images/val" / (row["stem"] + ".png")),
                            "targets": targets, "state": "old_scene", "hand_only": False,
                            "invisible_targets_excluded": 0, "tiny_targets_excluded": 0, "frame_band": "old_scene"})
    if len(records) != 80:
        raise ValueError("Expected the unchanged 80-image old validation split")
    return records


def evaluate(weights, records):
    setup_offline()
    import torch
    from ultralytics import YOLO
    model = YOLO(str(weights), task="segment")
    totals = {4: Counter(), 5: Counter()}
    frame_bands, instance_bands = defaultdict(Counter), defaultdict(Counter)
    by_state = defaultdict(Counter)
    hand = Counter(frames=0, false_positives=0, frames_with_false_positives=0)
    pair = Counter(both_visible_frames=0, both_matched_frames=0)
    examples = []
    started = time.monotonic()
    for offset in range(0, len(records), 8):
        group = records[offset:offset + 8]
        predictions = model.predict(source=[r["image"] for r in group], conf=CONFIDENCE, iou=.7, classes=[4, 5],
                                    retina_masks=True, imgsz=640, device="0", batch=8, verbose=False, max_det=100)
        for record, prediction in zip(group, predictions):
            classes = prediction.boxes.cls.cpu().numpy().astype(int).tolist() if prediction.boxes is not None else []
            confidences = prediction.boxes.conf.cpu().numpy().tolist() if prediction.boxes is not None else []
            masks = prediction.masks.data.cpu().numpy() > .5 if prediction.masks is not None else []
            counts, matches = match_masks(classes, masks, record["targets"])
            overall = counts[4] + counts[5]
            for cls in (4, 5):
                totals[cls].update(counts[cls])
            frame_bands[record["frame_band"]].update(overall)
            frame_bands[record["frame_band"]]["frames"] += 1
            by_state[str(record["state"])].update(overall)
            by_state[str(record["state"])]["frames"] += 1
            matched_targets = {m["gt_index"] for m in matches}
            for index, target in enumerate(record["targets"]):
                key = target["band"] + "/class" + str(target["class_id"] + 1)
                instance_bands[key]["tp" if index in matched_targets else "fn"] += 1
            if record["hand_only"]:
                hand["frames"] += 1
                hand["false_positives"] += len(classes)
                hand["frames_with_false_positives"] += bool(classes)
            both_visible = {t["class_id"] for t in record["targets"]} >= {4, 5}
            both_matched = both_visible and counts[4]["tp"] > 0 and counts[5]["tp"] > 0
            pair["both_visible_frames"] += both_visible
            pair["both_matched_frames"] += both_matched
            examples.append({"stem": record["stem"], "state": record["state"], "frame_band": record["frame_band"],
                             "hand_only": record["hand_only"], "predicted_classes_1based": [c + 1 for c in classes],
                             "confidences": confidences, "counts": {str(c + 1): dict(counts[c]) for c in (4, 5)},
                             "matches": matches, "both_matched": bool(both_matched),
                             "invisible_targets_excluded": record["invisible_targets_excluded"],
                             "tiny_targets_excluded": record["tiny_targets_excluded"]})
    hand_report = dict(hand, false_positives_per_frame=hand["false_positives"] / hand["frames"] if hand["frames"] else 0.0,
                       frames_with_false_positive_rate=hand["frames_with_false_positives"] / hand["frames"] if hand["frames"] else 0.0)
    pair_report = dict(pair, rate=pair["both_matched_frames"] / pair["both_visible_frames"] if pair["both_visible_frames"] else 0.0)
    report = {"weights": str(weights), "sha256": sha256(weights), "frames": len(records), "elapsed_s": time.monotonic() - started,
              "per_class_1based": {str(c + 1): scores(totals[c]) for c in (4, 5)}, "overall": scores(totals[4] + totals[5]),
              "frame_occlusion_bands": {k: dict(scores(v), frames=v["frames"]) for k, v in frame_bands.items()},
              "instance_visibility_recall": {k: {"tp": v["tp"], "fn": v["fn"], "recall": v["tp"] / max(1, v["tp"] + v["fn"])} for k, v in instance_bands.items()},
              "states": {k: dict(scores(v), frames=v["frames"]) for k, v in by_state.items()},
              "target_exclusions": {"zero_visible_pixels": sum(r["invisible_targets_excluded"] for r in records),
                                    "one_to_23_visible_pixels": sum(r["tiny_targets_excluded"] for r in records)},
              "hand_only": hand_report, "both_detected": pair_report, "examples": examples}
    del model
    torch.cuda.empty_cache()
    return report


def protocol():
    return {"confidence": CONFIDENCE, "nms_iou": .7, "visible_mask_iou": MASK_IOU, "classes_0based": [4, 5],
            "imgsz": 640, "max_det": 100, "batch": 8, "retina_masks": True,
            "prediction": "YOLO.predict ordinary best-class NMS, retina masks; no ground-truth input to predictor",
            "matching": "Classwise greedy descending visible-mask IoU, one-to-one, threshold >= .5",
            "occlusion_bands": "Visibility >= .85: low; [.5,.85): moderate; [.15,.5): heavy; < .15: extreme. Frame band uses minimum target visibility.",
            "minimum_visible_pixels": MIN_VISIBLE_PIXELS,
            "excluded_targets": "Zero visible pixels and 1..23 pixels excluded from TP/FN to align training labels; counts reported separately. Moderate/heavy/extreme targets with >=24 pixels remain evaluated.",
            "both_detected": "Denominator: both classes 05 and 06 have >=24 visible pixels. Numerator: each has a same-class visible-mask match."}


def selection_checks(candidate_val, candidate_old, baseline_val, baseline_old):
    """Precommitted validation-only gates, kept separate for CPU verification."""
    return {
        "overall_f1_gain_at_least_.01": candidate_val["overall"]["f1"] >= baseline_val["overall"]["f1"] + .01,
        "both_detected_drop_at_most_.02": candidate_val["both_detected"]["rate"] >= baseline_val["both_detected"]["rate"] - .02,
        "hand_only_fp_increase_at_most_.10": candidate_val["hand_only"]["false_positives_per_frame"] <= baseline_val["hand_only"]["false_positives_per_frame"] + .10,
        "old_clean_f1_drop_at_most_.03": candidate_old["overall"]["f1"] >= baseline_old["overall"]["f1"] - .03,
    }


def validate_and_select(candidates, dataset=DATA, baseline=BASELINE):
    setup_offline()
    selection_path = OUTPUT / "evaluation_selection.json"
    if selection_path.exists():
        raise RuntimeError("Selection already frozen; do not tune against an opened test split")
    validation = load_occlusion_split(dataset, "val")
    old = load_old_validation()
    baseline_val = evaluate(baseline, validation)
    baseline_old = evaluate(baseline, old)
    reports = []
    seen = {sha256(baseline)}
    for candidate in candidates:
        checksum = sha256(candidate)
        if checksum in seen:
            continue
        seen.add(checksum)
        current = {"weights": str(candidate), "validation": evaluate(candidate, validation), "old_validation": evaluate(candidate, old)}
        v, clean = current["validation"], current["old_validation"]
        checks = selection_checks(v, clean, baseline_val, baseline_old)
        current.update(selection_checks=checks, eligible=all(checks.values()))
        reports.append(current)
    eligible = [r for r in reports if r["eligible"]]
    winner = max(eligible, key=lambda r: r["validation"]["overall"]["f1"]) if eligible else None
    chosen = Path(winner["weights"]) if winner else baseline
    report = {"protocol": protocol(), "baseline": {"validation": baseline_val, "old_validation": baseline_old}, "candidates": reports,
              "selected_weights": str(chosen), "selected_sha256": sha256(chosen), "baseline_retained": winner is None,
              "selection_policy": "Precommitted four gates above; choose eligible highest validation F1. Otherwise retain baseline. Test pixels/results remain unopened until this selection file exists.",
              "test_evaluated": False, "synthetic_only": True}
    save_json(selection_path, report)
    print(json.dumps({"selected": str(chosen), "baseline_retained": winner is None,
                      "baseline_val_f1": baseline_val["overall"]["f1"],
                      "candidates": [{"weights": r["weights"], "f1": r["validation"]["overall"]["f1"], "gates": r["selection_checks"]} for r in reports]}), flush=True)
    return report


def final_test(dataset=DATA, baseline=BASELINE):
    selection_path = OUTPUT / "evaluation_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    output = OUTPUT / "evaluation_final_test.json"
    if output.exists():
        raise RuntimeError("Final test already evaluated; do not repeat model selection")
    chosen = Path(selection["selected_weights"])
    if sha256(chosen) != selection["selected_sha256"]:
        raise RuntimeError("Selected checkpoint changed after selection")
    if sha256(baseline) != selection["baseline"]["validation"]["sha256"]:
        raise RuntimeError("Baseline checkpoint changed after selection")
    setup_offline()
    test = load_occlusion_split(dataset, "test")
    baseline_result = evaluate(baseline, test)
    selected_result = baseline_result if sha256(baseline) == selection["selected_sha256"] else evaluate(chosen, test)
    report = {"protocol": protocol(), "selection_file": str(selection_path), "selection_sha256": sha256(selection_path),
              "baseline": baseline_result, "selected": selected_result, "baseline_retained": selection["baseline_retained"],
              "note": "Final test opened only after selection was frozen; test results cannot change the chosen checkpoint. Synthetic only, no real accuracy claim."}
    save_json(output, report)
    print(json.dumps({"final_test_baseline": baseline_result["overall"], "final_test_selected": selected_result["overall"],
                      "selected_weights": str(chosen)}), flush=True)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=DATA)
    ap.add_argument("--baseline", type=Path, default=BASELINE)
    ap.add_argument("--candidate", type=Path, action="append", default=[])
    ap.add_argument("--stage", choices=("validation", "test", "all"), default="validation")
    args = ap.parse_args()
    if args.stage in ("validation", "all"):
        if not args.candidate:
            ap.error("Provide at least one --candidate for validation selection")
        validate_and_select(args.candidate, args.dataset, args.baseline)
    if args.stage in ("test", "all"):
        final_test(args.dataset, args.baseline)


if __name__ == "__main__":
    main()
