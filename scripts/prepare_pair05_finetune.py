"""Bounded local 05/06 segmentation experiment; original weights remain untouched."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/pair05_finetune"
OUTPUT = ROOT / "final_results/pair05_finetune"
BASE = ROOT / "final_results/best.pt"
PROBE = ROOT / "final_results/pair05_probe"
SEED = 20261129
PROBE_STEMS = (
    "brick_complete_05_0000", "brick_complete_05_0001",
    "brick_complete_06_0002", "brick_complete_06_0003",
    "brick_complete_05_0028", "brick_complete_05_0092",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def bootstrap_probe_inputs(archive: Path, probe_directory: Path = PROBE):
    """Restore the fixed six real archive samples without replacing existing artifacts."""
    inputs = probe_directory / "inputs"
    manifest_path = inputs / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    if manifest is not None and {item["stem"] for item in manifest["examples"]} != set(PROBE_STEMS):
        raise ValueError("Existing probe manifest does not contain the fixed six held-out image stems")
    required = [inputs / (stem + suffix) for stem in PROBE_STEMS for suffix in (".png", ".json", "_K.json")]
    if manifest is not None and all(path.is_file() for path in required):
        return manifest
    inputs.mkdir(parents=True, exist_ok=True)
    examples = []
    prefix = "data/demo_monocular_pose_v1/raw/"
    with zipfile.ZipFile(archive) as source:
        for stem in PROBE_STEMS:
            image_entry = prefix + "images/" + stem + ".png"
            metadata_entry = prefix + "meta/" + stem + ".json"
            metadata = json.loads(source.read(metadata_entry))
            camera = metadata["camera"]
            matrix = [[camera["fx"], 0, camera["cx"]],
                      [0, camera["fy"], camera["cy"]], [0, 0, 1]]
            image_path = inputs / (stem + ".png")
            metadata_path = inputs / (stem + ".json")
            matrix_path = inputs / (stem + "_K.json")
            if not image_path.exists():
                image_path.write_bytes(source.read(image_entry))
            if not metadata_path.exists():
                save_json(metadata_path, metadata)
            if not matrix_path.exists():
                save_json(matrix_path, {"K": matrix, "width": camera["width"], "height": camera["height"],
                                        "source": "synthetic_render_camera_metadata"})
            examples.append({"stem": stem, "archive_entry": image_entry, "metadata_entry": metadata_entry,
                             "synthetic_instances_1based": [int(item["class_id"]) + 1 for item in metadata["instances"]],
                             "primary_class_1based": int(metadata["primary_class"]) + 1,
                             "seed": metadata.get("seed"), "K": matrix})
    if manifest is None:
        manifest = {"archive": str(archive.resolve()),
                    "note": "Fixed six held-out archive scenes. Inference receives full image and render camera K only; no GT labels, masks or poses.",
                    "examples": examples}
        save_json(manifest_path, manifest)
    return manifest


def prepare(archive):
    import cv2
    import numpy as np
    import yaml
    from build_dataset import polygon_lines

    if (DATA / "sources.json").exists():
        raise RuntimeError("Dataset already exists; inspect/reuse it explicitly rather than overwrite the experiment")
    manifest = bootstrap_probe_inputs(archive)
    probe_names = {row["stem"] for row in manifest["examples"]}
    probe_hashes = {digest((PROBE / "inputs" / (name + ".png")).read_bytes()) for name in probe_names}
    names = yaml.safe_load((ROOT / "configs/demo_classes.yaml").read_text(encoding="utf-8"))["names"]
    assert len(names) == 20 and names[4] == "brick_complete_05" and names[5] == "brick_complete_06"
    rows = []
    skipped = []
    with zipfile.ZipFile(archive) as z:
        metadata_names = sorted(n for n in z.namelist() if n.startswith("data/demo_monocular_pose_v1/raw/meta/") and n.endswith(".json"))
        target, negatives = [], []
        for name in metadata_names:
            metadata = json.loads(z.read(name))
            item = (name, metadata)
            (target if any(i["class_id"] in (4, 5) for i in metadata["instances"]) else negatives).append(item)
        negatives.sort(key=lambda item: digest((str(SEED) + item[0]).encode()))
        selected = target + negatives[:80]
        seen_hashes = set()
        for metadata_name, metadata in selected:
            stem = Path(metadata_name).stem
            image_name = metadata_name.replace("/meta/", "/images/").replace(".json", ".png")
            mask_name = metadata_name.replace("/meta/", "/masks/").replace(".json", ".png")
            image_bytes = z.read(image_name)
            sha = digest(image_bytes)
            if sha in seen_hashes:
                skipped.append({"stem": stem, "reason": "duplicate_image_sha256", "sha256": sha})
                continue
            seen_hashes.add(sha)
            if stem in probe_names or sha in probe_hashes:
                split = "probe"
            else:
                split = "val" if int(digest((str(SEED) + sha).encode())[:8], 16) % 5 == 0 else "train"
            mask = cv2.imdecode(np.frombuffer(z.read(mask_name), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if mask is None or mask.ndim != 2:
                raise ValueError("Invalid instance mask " + mask_name)
            lines, labels = [], []
            for instance in metadata["instances"]:
                class_id = int(instance["class_id"])
                if class_id not in (4, 5):
                    continue
                polygon = polygon_lines(mask == int(instance["mask_id"]), class_id)
                if not polygon:
                    skipped.append({"stem": stem, "reason": "tiny_or_empty_polygon", "mask_id": instance["mask_id"], "class_id": class_id})
                lines.extend(polygon)
                labels.extend([class_id] * len(polygon))
            image_path = DATA / "images" / split / (stem + ".png")
            label_path = DATA / "labels" / split / (stem + ".txt")
            image_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(image_bytes)
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            rows.append({"stem": stem, "split": split, "sha256": sha, "image_archive_entry": image_name,
                         "mask_archive_entry": mask_name, "metadata_archive_entry": metadata_name,
                         "source_classes_0based": [i["class_id"] for i in metadata["instances"]],
                         "label_classes_0based": labels, "seed": metadata.get("seed"), "K": metadata["camera"],
                         "negative": not any(i["class_id"] in (4, 5) for i in metadata["instances"])})
    assert not any(r["split"] in ("train", "val") and (r["stem"] in probe_names or r["sha256"] in probe_hashes) for r in rows)
    assert len({r["sha256"] for r in rows}) == len(rows)
    assert sum(r["split"] == "probe" for r in rows) == 6
    config = {"path": str(DATA.resolve()), "train": "images/train", "val": "images/val", "test": "images/probe", "nc": 20, "names": names}
    (DATA / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    summary = {"archive": str(archive.resolve()), "seed": SEED, "selected_pair_scenes": len(target), "selected_nonpair_scenes": min(80, len(negatives)),
               "images_by_split": dict(Counter(r["split"] for r in rows)),
               "instances_by_split": {s: dict(Counter(c for r in rows if r["split"] == s for c in r["label_classes_0based"])) for s in ("train", "val", "probe")},
               "split_policy": "Whole-image SHA256 deterministic 80/20 train/val; all six existing probe images/hashes excluded from both; duplicate hashes removed.",
               "scope": "Restricted05/06 model with unchanged20-class head/order. All other instances intentionally treated as background; not a general20-class replacement.",
               "polygon_policy": "Existing build_dataset.polygon_lines: largest external contour, area>=8px, polygon approximation; holes not represented.",
               "skipped": skipped, "sources": rows}
    save_json(DATA / "sources.json", summary)
    return summary


def metric_report(metric):
    result = {"aggregate": {k: float(v) for k, v in metric.results_dict.items()}, "per_class": {}}
    for index, class_id in enumerate(metric.box.ap_class_index.tolist()):
        result["per_class"][str(int(class_id))] = {
            "class_1based": int(class_id) + 1,
            "box_precision": float(metric.box.p[index]), "box_recall": float(metric.box.r[index]),
            "box_map50": float(metric.box.ap50[index]), "box_map50_95": float(metric.box.ap[index]),
            "mask_precision": float(metric.seg.p[index]), "mask_recall": float(metric.seg.r[index]),
            "mask_map50": float(metric.seg.ap50[index]), "mask_map50_95": float(metric.seg.ap[index])}
    return result


def evaluate(weights, label):
    from ultralytics import YOLO
    model = YOLO(str(weights), task="segment")
    result = model.val(data=str(DATA / "data.yaml"), imgsz=640, batch=8, device="0", workers=0,
                       classes=[4, 5], plots=True, save_json=False, project=str(OUTPUT), name=label,
                       exist_ok=False, verbose=False)
    report = metric_report(result)
    report.update(weights=str(weights), classes_filter_0based=[4, 5], note="Synthetic validation only; nonpair detections filtered for this pair-restricted comparison.")
    save_json(OUTPUT / (label + ".json"), report)
    del model
    return report


def probe(weights, label):
    import cv2
    import numpy as np
    from cad_pose_runtime import CadPoseRuntime
    from cad_pose_demo import render_preview
    runtime = CadPoseRuntime(weights, ROOT / "final_results/rotation_regressor_v4_occlusion_best.pt", device="0")
    source = json.loads((PROBE / "inputs/manifest.json").read_text(encoding="utf-8"))
    rows = []
    destination = OUTPUT / label
    destination.mkdir(parents=True, exist_ok=True)
    for item in source["examples"]:
        frame = cv2.imread(str(PROBE / "inputs" / (item["stem"] + ".png")))
        matrix = np.asarray(item["K"])
        # Inference accepts only full image and camera intrinsics, never GT labels/masks/poses.
        observations, stats = runtime.predict(frame, matrix, conf=.35, max_instances=8)
        canvas, records = render_preview(frame, observations, runtime.box_points, matrix,
                                         np.array([0, 0, frame.shape[1], frame.shape[0]]), False, 0, .35, stats, False)
        cv2.imwrite(str(destination / (item["stem"] + ".jpg")), canvas)
        rows.append({"stem": item["stem"], "source_classes_1based": item["synthetic_instances_1based"],
                     "predicted_classes_1based": [int(o["class_id"]) + 1 for o in observations],
                     "pose_count": stats["solved_poses"], "predictions": records, "stats": stats})
    save_json(destination / "report.json", {"weights": str(weights), "conf": .35, "ground_truth_inputs": [], "examples": rows})
    del runtime
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=ROOT.parent / "data.zip")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--max-seconds", type=int, default=300)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.epochs <= 15 or not 30 <= args.max_seconds <= 300:
        ap.error("Bounded experiment requires1..15 epochs and30..300 seconds")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(OUTPUT / "ultralytics_config")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    before_hash = digest(BASE.read_bytes())
    summary = prepare(args.archive)
    save_json(OUTPUT / "data_summary.json", {k: v for k, v in summary.items() if k != "sources"})
    print(json.dumps({"prepared": summary["images_by_split"], "instances": summary["instances_by_split"]}), flush=True)
    if args.prepare_only:
        return
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available; no unbounded CPU fallback")
    before = evaluate(BASE, "baseline_val")
    torch.cuda.empty_cache()
    baseline_probes = probe(BASE, "baseline_probe")
    torch.cuda.empty_cache()
    model = YOLO(str(BASE), task="segment")
    train_started = time.monotonic()
    def enforce_bound(trainer):
        if time.monotonic() - train_started >= args.max_seconds:
            trainer.stop = True
    model.add_callback("on_train_batch_end", enforce_bound)
    config = dict(data=str(DATA / "data.yaml"), epochs=args.epochs, patience=5, imgsz=640, batch=8, device="0", amp=True,
                  workers=0, cache=False, pretrained=True, project=str(OUTPUT), name="train", exist_ok=False,
                  optimizer="AdamW", lr0=.001, lrf=.1, weight_decay=.0005, warmup_epochs=1,
                  mosaic=0.0, mixup=0.0, copy_paste=0.0, close_mosaic=0, degrees=15.0, translate=.1, scale=.25,
                  seed=SEED, deterministic=True, plots=True, save=True, save_period=-1, verbose=False)
    save_json(OUTPUT / "requested_train_config.json", dict(config, max_training_seconds=args.max_seconds,
                                                          source_checkpoint_sha256=before_hash))
    model.train(**config)
    train_elapsed = time.monotonic() - train_started
    best = Path(model.trainer.best)
    if not best.is_file():
        raise RuntimeError("Training did not produce best.pt")
    save_dir = Path(model.trainer.save_dir)
    del model
    torch.cuda.empty_cache()
    after = evaluate(best, "candidate_val")
    torch.cuda.empty_cache()
    probes = probe(best, "candidate_probe")
    assert digest(BASE.read_bytes()) == before_hash, "Original checkpoint changed"
    report = {"baseline_weights": str(BASE), "baseline_sha256": before_hash, "candidate_weights": str(best),
              "candidate_sha256": digest(best.read_bytes()), "train_elapsed_s": train_elapsed,
              "training_directory": str(save_dir), "baseline_validation": before, "candidate_validation": after,
              "baseline_probe": baseline_probes, "candidate_probe": probes,
              "limitations": ["Synthetic-only small deterministic validation and six selected held-out probes; not real-camera performance.",
                              "Original checkpoint may have previously seen these synthetic images; only this finetune split is proven disjoint.",
                              "Other18 classes were treated as background; candidate only intended for restricted05/06 use.",
                              "Rotation checkpoint unchanged; solver acceptance does not establish pose correctness or physical connection."]}
    save_json(OUTPUT / "comparison.json", report)
    print(json.dumps({"candidate": str(best), "train_elapsed_s": train_elapsed,
                      "before": before["per_class"], "after": after["per_class"],
                      "probe": [{k:r[k] for k in ("stem", "predicted_classes_1based", "pose_count")} for r in probes]}), flush=True)


if __name__ == "__main__":
    main()
