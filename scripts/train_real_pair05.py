"""Reviewed real-video segmentation adaptation; fixed 20-class mapping and isolated evaluation."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

from evaluate_pair05_occlusion import match_masks, scores, load_occlusion_split, load_old_validation

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/real_pair05_v1"
DEFAULT_OUTPUT = ROOT / "final_results/real_pair05_v1"
DEFAULT_BASELINE = ROOT / "final_results/pair05_occlusion_best.pt"
SEED = 20261201
CONF = .35
MIN_PIXELS = 24


def file_sha(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def offline(output):
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics_config")


def relative_file(dataset, row, kind):
    path = Path(row.get(kind, f"{'meta' if kind == 'meta' else kind + 's'}/{row['split']}/{row['stem']}{'.json' if kind == 'meta' else '.txt' if kind == 'label' else '.png'}"))
    return path if path.is_absolute() else dataset / path


def require_reviewed(rows, min_gap):
    if not rows or any(row.get("annotation_status") != "reviewed" for row in rows):
        raise ValueError("All listed frames must have annotation_status='reviewed' before preparation or inference")
    groups = {split: [row for row in rows if row["split"] == split] for split in ("train", "val", "test")}
    if any(not group for group in groups.values()) or sum(map(len, groups.values())) != len(rows):
        raise ValueError("Require nonempty train/val/test splits and no unknown split names")
    video_ids = {split: {row["video_id"] for row in group} for split, group in groups.items()}
    if len(video_ids["train"]) != 1 or video_ids["val"] != video_ids["train"] or len(video_ids["test"]) != 1 or video_ids["test"] & video_ids["train"]:
        raise ValueError("Train/late-validation must share one recording; the other complete recording is test-only")
    gap = min(float(r["timestamp_s"]) for r in groups["val"]) - max(float(r["timestamp_s"]) for r in groups["train"])
    if gap + 1e-6 < min_gap:
        raise ValueError(f"Train/validation temporal gap {gap:.6f}s is below {min_gap}s")
    seen_frames, seen_stems, video_hashes = set(), set(), {}
    for row in rows:
        key = (row["video_id"], int(row["frame_index"]))
        if key in seen_frames or row["stem"] in seen_stems:
            raise ValueError("Duplicate source frame or stem")
        seen_frames.add(key)
        seen_stems.add(row["stem"])
        digest = row["source_video_sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdefABCDEF" for c in digest):
            raise ValueError("Missing/invalid source video SHA256")
        if row["video_id"] in video_hashes and video_hashes[row["video_id"]] != digest:
            raise ValueError("One recording ID has inconsistent source hashes")
        video_hashes[row["video_id"]] = digest
    if len(set(video_hashes.values())) != len(video_hashes):
        raise ValueError("Train/test recording IDs refer to identical source video bytes")
    return groups, gap, video_hashes


def reviewed_targets(dataset, row, check_labels=False):
    import cv2
    import numpy as np
    metadata = json.loads(relative_file(dataset, row, "meta").read_text(encoding="utf-8"))
    method = str(metadata.get("annotation_method", metadata.get("annotation_source", ""))).strip()
    if not method:
        raise ValueError("Reviewed metadata needs an independent annotation method: " + row["stem"])
    declared = (method + " " + str(metadata.get("annotation_source", ""))).lower()
    # A truthful negative statement is not a declaration of predicted labels.
    declared = declared.replace("no_model_predictions", "independent_pixels")
    if metadata.get("annotation_source") != "independent_cv_manual" or metadata.get("is_pseudo_label") or metadata.get("model_prediction_as_ground_truth") or any(s in declared for s in ("pseudo_label", "model_prediction", "yolo_prediction")):
        raise ValueError("Model predictions cannot be used as ground-truth annotations")
    mask = cv2.imread(str(relative_file(dataset, row, "mask")), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.ndim != 2 or not set(np.unique(mask).tolist()) <= {0, 1, 2}:
        raise ValueError("Visible mask must contain only background0, instance1=05, instance2=06")
    targets, excluded, ids = [], Counter(zero_pixels=0, one_to_23_pixels=0), set()
    for instance in metadata.get("instances", []):
        cls, identity = int(instance["class_id"]), int(instance["mask_id"])
        if (cls, identity) not in ((4, 1), (5, 2)) or identity in ids:
            raise ValueError("Real class/instance mapping must remain (4,1) and (5,2), with unique instances")
        ids.add(identity)
        visible = mask == identity
        pixels = int(np.count_nonzero(visible))
        if pixels < MIN_PIXELS:
            excluded["zero_pixels" if pixels == 0 else "one_to_23_pixels"] += 1
        else:
            targets.append({"class_id": cls, "mask": visible, "visible_pixels": pixels})
    if any(value and value not in ids for value in np.unique(mask)):
        raise ValueError("Visible mask has an instance absent from reviewed metadata")
    quality = {}
    if check_labels:
        h, w = mask.shape
        unions = {4: np.zeros_like(mask, dtype=np.uint8), 5: np.zeros_like(mask, dtype=np.uint8)}
        found = set()
        for line in relative_file(dataset, row, "label").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            cls = int(parts[0])
            coordinates = np.array([float(v) for v in parts[1:]], dtype=float)
            if cls not in (4, 5) or coordinates.size < 6 or coordinates.size % 2 or not np.all(np.isfinite(coordinates)) or np.any((coordinates < 0) | (coordinates > 1)):
                raise ValueError("Malformed YOLO segmentation polygon")
            polygon = np.rint(coordinates.reshape(-1, 2) * [w, h]).astype(np.int32)
            cv2.fillPoly(unions[cls], [polygon], 1)
            found.add(cls)
        if found != {t["class_id"] for t in targets}:
            raise ValueError("YOLO target classes differ from eligible reviewed masks: " + row["stem"])
        for target in targets:
            polygon = unions[target["class_id"]] > 0
            union = np.count_nonzero(polygon | target["mask"])
            quality[str(target["class_id"] + 1)] = float(np.count_nonzero(polygon & target["mask"]) / max(1, union))
    return targets, dict(excluded), mask.shape, method, quality


def policy():
    return {"confidence": CONF, "nms_iou": .7, "mask_iou": .5, "minimum_visible_pixels": MIN_PIXELS,
            "classes_0based": [4, 5], "retina_masks": True, "imgsz": 640,
            "real_improvement": "F1 gain >=.03 OR baselineF1>.90 with noF1drop and strictly fewerFP",
            "per_class_recall_max_drop": .10, "synthetic_validation_f1_max_drop": .05,
            "test_policy": "Entire clean/static recording held out. Model selection uses only temporal real validation and synthetic validation. Test inference only after selection is frozen.",
            "limitations": "Both recordings share session/background. Temporal validation is correlated with training. Clean/static cross-recording test does not establish handheld or new-environment performance."}


def prepare(args):
    import cv2
    import yaml
    manifest = json.loads((args.dataset / "sources.json").read_text(encoding="utf-8"))
    listed = manifest["sources"]
    if any(row.get("annotation_status") not in ("reviewed", "excluded") for row in listed):
        raise ValueError("Annotation review is still pending; preparation and GPU work are gated")
    excluded_rows = [row for row in listed if row["annotation_status"] == "excluded"] + manifest.get("excluded_sources", [])
    if any(not row.get("exclusion_reason", row.get("reason")) for row in excluded_rows):
        raise ValueError("Each pre-training exclusion needs a recorded raw-quality reason")
    exclusions = [{key: row.get(key) for key in ("stem", "video_id", "frame_index", "timestamp_s", "source_video_sha256", "exclusion_reason", "reason")} for row in excluded_rows]
    rows = [row for row in listed if row["annotation_status"] == "reviewed"]
    groups, gap, video_hashes = require_reviewed(rows, args.min_gap_seconds)
    audit_rows, ownership = [], {}
    for row in rows:
        hashes = {kind: file_sha(relative_file(args.dataset, row, kind)) for kind in ("image", "mask", "meta", "label")}
        if row.get("image_sha256") and row["image_sha256"] != hashes["image"]:
            raise ValueError("Extracted image changed since provenance recording")
        if hashes["image"] in ownership and ownership[hashes["image"]] != row["split"]:
            raise ValueError("Identical image bytes cross dataset splits")
        ownership[hashes["image"]] = row["split"]
        targets, excluded, shape, method, quality = reviewed_targets(args.dataset, row, True)
        image = cv2.imread(str(relative_file(args.dataset, row, "image")))
        if image is None or image.shape[:2] != shape:
            raise ValueError("Image and reviewed mask coordinates differ")
        audit_rows.append({"stem": row["stem"], "split": row["split"], "video_id": row["video_id"],
                           "frame_index": row["frame_index"], "timestamp_s": row["timestamp_s"],
                           "source_video_sha256": row["source_video_sha256"], "hashes": hashes,
                           "shape_hw": list(shape), "eligible_classes_0based": [t["class_id"] for t in targets],
                           "excluded": excluded, "annotation_method": method, "polygon_mask_iou": quality})
    rehearsal = []
    for name, count in (("pair05_occlusion_v1", 120), ("pair05_finetune", 40)):
        directory = ROOT / "data" / name
        data = json.loads((directory / "sources.json").read_text(encoding="utf-8"))
        candidates = [r for r in data["sources"] if r["split"] == "train" and (name != "pair05_occlusion_v1" or r.get("has_hand"))]
        candidates.sort(key=lambda r: hashlib.sha256((str(SEED) + name + r["stem"]).encode()).hexdigest())
        if len(candidates) < count:
            raise ValueError("Insufficient training-only synthetic rehearsal sources")
        for row in candidates[:count]:
            path = directory / row.get("image", f"images/train/{row['stem']}.png")
            label_path = directory / row.get("label", f"labels/train/{row['stem']}.txt")
            checksum = file_sha(path)
            recorded = row.get("sha256")
            expected_image = recorded.get("image") if isinstance(recorded, dict) else recorded
            if expected_image and expected_image != checksum:
                raise ValueError("Synthetic rehearsal image changed since its source manifest")
            if checksum in ownership:
                raise ValueError("Synthetic rehearsal image duplicates a real source")
            label_sha = file_sha(label_path)
            if isinstance(recorded, dict) and recorded.get("label") and recorded["label"] != label_sha:
                raise ValueError("Synthetic rehearsal label changed since its source manifest")
            rehearsal.append({"origin": name, "stem": row["stem"], "split": "train", "image": str(path.resolve()),
                              "sha256": checksum, "label_sha256": label_sha})
    names = yaml.safe_load((ROOT / "configs/demo_classes.yaml").read_text(encoding="utf-8"))["names"]
    if len(names) != 20 or names[4] != "brick_complete_05" or names[5] != "brick_complete_06":
        raise ValueError("The exact20-class CAD/runtime mapping must be preserved")
    fingerprint_data = {"real": audit_rows, "exclusions": exclusions, "rehearsal": [{k:v for k,v in r.items() if k != "image"} for r in rehearsal],
                        "baseline_sha256": file_sha(args.baseline), "policy": policy(), "real_repeats": 3}
    fingerprint = hashlib.sha256(json.dumps(fingerprint_data, sort_keys=True).encode()).hexdigest()
    audit_path = args.output / "data_audit.json"
    if audit_path.exists():
        previous = json.loads(audit_path.read_text(encoding="utf-8"))
        if previous["data_fingerprint"] != fingerprint:
            raise ValueError("Data/annotations/policy changed; choose a new output directory instead of overwriting an experiment")
        return previous
    args.output.mkdir(parents=True, exist_ok=True)
    train_paths = [str(relative_file(args.dataset, row, "image").resolve()) for row in groups["train"]] * 3
    train_paths += [r["image"] for r in rehearsal]
    train_list = args.output / "train_images.txt"
    val_list = args.output / "val_images.txt"
    train_list.write_text("\n".join(train_paths) + "\n", encoding="utf-8")
    val_list.write_text("\n".join(str(relative_file(args.dataset, row, "image").resolve()) for row in groups["val"]) + "\n", encoding="utf-8")
    config = {"path": str(ROOT), "train": str(train_list.resolve()), "val": str(val_list.resolve()), "nc": 20, "names": names}
    (args.output / "training_data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    audit = {"data_fingerprint": fingerprint, "reviewed": True, "counts": {k:len(v) for k,v in groups.items()},
             "source_videos_sha256": video_hashes, "real_train_val_gap_seconds": gap,
             "unique_image_count": len(ownership), "real_frame_count": len(rows), "real_train_repeats": 3,
             "effective_training_images": len(train_paths), "baseline_sha256": fingerprint_data["baseline_sha256"],
             "metric_ground_truth": "Reviewed raw visible masks from independent CV/manual correction; never model predictions.",
             "visibility": "No amodal masks or visibility fractions invented for real video.",
             "privacy": "Local real-video frames; no network upload or publication is performed.",
             "records": audit_rows, "pretraining_raw_quality_exclusions": exclusions,
             "synthetic_rehearsal": rehearsal, "selection_policy": policy()}
    save_json(audit_path, audit)
    save_json(args.output / "selection_policy.json", policy())
    return audit


def real_records(dataset, split):
    records = []
    for row in json.loads((dataset / "sources.json").read_text(encoding="utf-8"))["sources"]:
        if row["split"] != split or row.get("annotation_status") != "reviewed":
            continue
        targets, excluded, _, _, _ = reviewed_targets(dataset, row)
        records.append({"stem": row["stem"], "image": str(relative_file(dataset, row, "image")), "targets": targets,
                        "video_id": row["video_id"], "timestamp_s": row["timestamp_s"], "excluded": excluded})
    return records


def evaluate(weights, records, output):
    offline(output)
    import torch
    from ultralytics import YOLO
    model = YOLO(str(weights), task="segment")
    totals, pairs, examples = {4: Counter(), 5: Counter()}, Counter(eligible=0, matched=0), []
    for offset in range(0, len(records), 8):
        group = records[offset:offset + 8]
        results = model.predict(source=[r["image"] for r in group], conf=CONF, iou=.7, classes=[4, 5], retina_masks=True,
                                imgsz=640, device="0", batch=8, verbose=False, max_det=100)
        for record, result in zip(group, results):
            classes = result.boxes.cls.cpu().numpy().astype(int).tolist() if result.boxes is not None else []
            masks = result.masks.data.cpu().numpy() > .5 if result.masks is not None else []
            counts, matches = match_masks(classes, masks, record["targets"])
            for cls in (4, 5):
                totals[cls].update(counts[cls])
            both = {t["class_id"] for t in record["targets"]} >= {4, 5}
            matched = both and counts[4]["tp"] > 0 and counts[5]["tp"] > 0
            pairs["eligible"] += both
            pairs["matched"] += matched
            examples.append({"stem": record["stem"], "video_id": record.get("video_id"), "timestamp_s": record.get("timestamp_s"),
                             "predicted_classes_1based": [c + 1 for c in classes], "matches": matches,
                             "counts": {str(c + 1): dict(counts[c]) for c in (4, 5)}, "both_matched": bool(matched),
                             "excluded": record.get("excluded", {})})
    report = {"checkpoint_sha256": file_sha(weights), "frames": len(records), "overall": scores(totals[4] + totals[5]),
              "per_class_1based": {str(c + 1): scores(totals[c]) for c in (4, 5)},
              "both_detected": dict(pairs, rate=pairs["matched"] / pairs["eligible"] if pairs["eligible"] else 0), "examples": examples}
    del model
    torch.cuda.empty_cache()
    return report


def gates(candidate, baseline):
    real, prior = candidate["real_validation"], baseline["real_validation"]
    gain = real["overall"]["f1"] >= prior["overall"]["f1"] + .03 - 1e-12
    already_high = prior["overall"]["f1"] > .90 and real["overall"]["f1"] + 1e-12 >= prior["overall"]["f1"] and real["overall"]["fp"] < prior["overall"]["fp"]
    return {"real_improvement": gain or already_high,
            "each_class_recall_drop_at_most_.10": all(real["per_class_1based"][c]["recall"] + 1e-12 >= prior["per_class_1based"][c]["recall"] - .10 for c in ("5", "6")),
            "synthetic_validation_f1_drop_at_most_.05": candidate["synthetic_validation"]["overall"]["f1"] + 1e-12 >= baseline["synthetic_validation"]["overall"]["f1"] - .05}


def validation_suite(weights, args):
    return {"weights": str(weights), "checkpoint_sha256": file_sha(weights),
            "real_validation": evaluate(weights, real_records(args.dataset, "val"), args.output),
            "synthetic_validation": evaluate(weights, load_occlusion_split(ROOT / "data/pair05_occlusion_v1", "val"), args.output),
            "old_clean_diagnosis": evaluate(weights, load_old_validation(), args.output)}


def baseline_validation(args, audit):
    path = args.output / "baseline_validation.json"
    if path.exists():
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["data_fingerprint"] != audit["data_fingerprint"] or report["checkpoint_sha256"] != file_sha(args.baseline):
            raise ValueError("Cached baseline is incompatible with current reviewed data or checkpoint")
        return report
    report = validation_suite(args.baseline, args)
    report.update(data_fingerprint=audit["data_fingerprint"], protocol=policy())
    save_json(path, report)
    return report


def select(args, audit, candidates):
    path = args.output / "selection.json"
    if path.exists():
        raise ValueError("Selection already frozen; test results must not change model selection")
    baseline = baseline_validation(args, audit)
    tested, seen = [], {file_sha(args.baseline)}
    for weights in candidates:
        checksum = file_sha(weights)
        if checksum in seen:
            continue
        seen.add(checksum)
        report = validation_suite(weights, args)
        report["gates"] = gates(report, baseline)
        report["eligible"] = all(report["gates"].values())
        tested.append(report)
    eligible = [r for r in tested if r["eligible"]]
    winner = max(eligible, key=lambda r: (r["real_validation"]["overall"]["f1"], -r["real_validation"]["overall"]["fp"])) if eligible else baseline
    selection = {"data_fingerprint": audit["data_fingerprint"], "protocol": policy(), "baseline": baseline, "candidates": tested,
                 "selected_weights": winner["weights"], "selected_sha256": winner["checkpoint_sha256"],
                 "baseline_retained": winner is baseline, "test_inference_performed": False}
    save_json(path, selection)
    print(json.dumps({"selected_weights": selection["selected_weights"], "baseline_retained": selection["baseline_retained"],
                      "candidate_gates": [r["gates"] for r in tested]}), flush=True)
    return selection


def final_test(args, audit):
    path = args.output / "final_test.json"
    if path.exists():
        raise ValueError("Final test already evaluated; do not tune or repeat selection")
    selection_path = args.output / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    weights = Path(selection["selected_weights"])
    if selection["data_fingerprint"] != audit["data_fingerprint"] or file_sha(weights) != selection["selected_sha256"] or file_sha(args.baseline) != audit["baseline_sha256"]:
        raise ValueError("Frozen data or weights changed before test inference")
    records = real_records(args.dataset, "test")
    baseline = evaluate(args.baseline, records, args.output)
    candidate = baseline if selection["baseline_retained"] else evaluate(weights, records, args.output)
    result = {"protocol": policy(), "selection_sha256": file_sha(selection_path), "selected_sha256": selection["selected_sha256"],
              "baseline": baseline, "selected": candidate, "baseline_retained": selection["baseline_retained"],
              "test_scope": "One clean/static recording from the same session/background; frames are temporally correlated. No independent handheld/new-environment accuracy claim."}
    save_json(path, result)
    print(json.dumps({"test_baseline": baseline["overall"], "test_selected": candidate["overall"]}), flush=True)


def train(args, audit):
    if any((args.output / name).exists() for name in ("training_config.json", "selection.json", "final_test.json")):
        raise ValueError("Training already started or selection frozen; use a new output directory for another experiment")
    baseline_validation(args, audit)
    import torch
    from ultralytics import YOLO
    model = YOLO(str(args.baseline), task="segment")
    expected = {i: f"brick_complete_{i + 1:02d}" for i in range(20)}
    if model.names != expected:
        raise ValueError("Checkpoint does not preserve the 20-class head mapping")
    started, batches, limit = time.monotonic(), set(), False
    def epoch_guard(trainer):
        batches.add(int(trainer.batch_size))
        if trainer.batch_size not in (8, 4):
            raise RuntimeError("Only one OOM retry from batch8 to batch4 is allowed")
    def bound(trainer):
        nonlocal limit
        if time.monotonic() - started >= args.max_seconds:
            limit, trainer.stop = True, True
    model.add_callback("on_train_epoch_start", epoch_guard)
    model.add_callback("on_train_batch_end", bound)
    config = dict(data=str(args.output / "training_data.yaml"), epochs=args.epochs, patience=4, imgsz=640, batch=8,
                  device="0", amp=True, workers=0, cache=False, pretrained=True, freeze=args.freeze,
                  project=str(args.output), name="training", exist_ok=False, optimizer="AdamW", lr0=.0002, lrf=.2,
                  warmup_epochs=1., warmup_bias_lr=.0002, weight_decay=.0005, mosaic=0., mixup=0., copy_paste=0.,
                  close_mosaic=0, degrees=5., translate=.05, scale=.10, seed=SEED, deterministic=True,
                  plots=True, save=True, verbose=False)
    save_json(args.output / "training_config.json", dict(config, max_training_seconds=args.max_seconds,
                                                         baseline_sha256=audit["baseline_sha256"], data_fingerprint=audit["data_fingerprint"]))
    try:
        model.train(**config)
    except Exception as error:
        save_json(args.output / "training_failure.json", {"exception_type": type(error).__name__, "message": str(error),
                  "elapsed_seconds": time.monotonic() - started, "batches": sorted(batches),
                  "original_checkpoint_unchanged": file_sha(args.baseline) == audit["baseline_sha256"]})
        raise
    candidates = [Path(model.trainer.best), Path(model.trainer.last)]
    save_json(args.output / "training_completed.json", {"epochs_reached": int(model.trainer.epoch) + 1,
              "training_call_seconds": time.monotonic() - started, "time_limit_triggered": limit, "batches": sorted(batches),
              "timing_note": "Gradient batches bounded; final validation/plots may add wrap-up time."})
    del model
    torch.cuda.empty_cache()
    if file_sha(args.baseline) != audit["baseline_sha256"]:
        raise ValueError("Original checkpoint changed")
    select(args, audit, candidates)
    if not args.defer_test:
        final_test(args, audit)
    else:
        print("Test inference deferred; validation selection is saved. Await coordinating-task release before --mode test.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--mode", choices=("prepare", "evaluate", "train", "test"), default="prepare")
    parser.add_argument("--candidate", type=Path, action="append", default=[])
    parser.add_argument("--gpu-approved", action="store_true", help="Set only after coordinating task releases reviewed labels and the GPU")
    parser.add_argument("--defer-test", action="store_true", help="Save validation selection after training without any held-out test inference")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--max-seconds", type=int, default=360)
    parser.add_argument("--freeze", type=int, choices=(0, 10), default=10)
    parser.add_argument("--min-gap-seconds", type=float, default=4.5)
    args = parser.parse_args()
    args.dataset, args.output, args.baseline = (path.resolve() for path in (args.dataset, args.output, args.baseline))
    args.candidate = [path.resolve() for path in args.candidate]
    if not 1 <= args.epochs <= 12 or not 30 <= args.max_seconds <= 360 or args.min_gap_seconds < 4.5 or len(args.candidate) > 2:
        parser.error("Require<=12epochs,30..360seconds,>=4.5s temporal gap and<=2 candidate checkpoints")
    if args.mode != "prepare" and not args.gpu_approved:
        parser.error("GPU modes require coordinating-task release of reviewed labels and GPU (--gpu-approved)")
    audit = prepare(args)
    print(json.dumps({"prepared": audit["counts"], "effective_training_images": audit["effective_training_images"],
                      "gap_seconds": audit["real_train_val_gap_seconds"], "data_fingerprint": audit["data_fingerprint"]}), flush=True)
    if args.mode == "prepare":
        return
    offline(args.output)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU0 unavailable; no CPU training fallback")
    if args.mode == "evaluate":
        select(args, audit, args.candidate) if args.candidate else baseline_validation(args, audit)
    elif args.mode == "test":
        final_test(args, audit)
    else:
        train(args, audit)


if __name__ == "__main__":
    main()
