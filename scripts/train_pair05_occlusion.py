"""Bounded local hand-occlusion finetune with clean rehearsal and held-out model selection."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from evaluate_pair05_occlusion import (ROOT, DATA, OUTPUT, BASELINE, save_json, sha256, setup_offline,
                                        sources, source_path, validate_and_select, final_test)

SEED = 20261130


def prepare_mixture(dataset=DATA):
    import yaml
    summary = json.loads((dataset / "dataset_summary.json").read_text(encoding="utf-8"))
    if summary.get("complete") is not True:
        raise RuntimeError("Dataset generation is not complete; training is gated")
    rows = sources(dataset)
    counts = Counter(row["split"] for row in rows)
    if counts != {"train": 320, "val": 80, "test": 80}:
        raise ValueError("Expected 320 training, 80 validation, and 80 test independent source scenes")
    seen_stems = {}
    for row in rows:
        stem = row["stem"]
        if stem in seen_stems:
            raise ValueError("Repeated source stem across dataset: " + stem)
        seen_stems[stem] = row["split"]
    # Inspect split-level provenance only; never open finaltest images/labels/metadata here.
    for key in ("seed", "scene_seed", "scene_id", "image_sha256", "sha256"):
        ownership = {}
        for row in rows:
            value = row.get(key)
            if value is None:
                continue
            if isinstance(value, dict):
                value = value.get("image")
                if value is None:
                    continue
            value = str(value)
            if value in ownership and ownership[value] != row["split"]:
                raise ValueError(f"Cross-split leakage in {key}: {value}")
            ownership[value] = row["split"]
    old_data = ROOT / "data/pair05_finetune"
    old_manifest = json.loads((old_data / "sources.json").read_text(encoding="utf-8"))
    old_train = [row for row in old_manifest["sources"] if row["split"] == "train"]
    old_train.sort(key=lambda row: hashlib.sha256((str(SEED) + row["sha256"]).encode()).hexdigest())
    selected = old_train[:200]
    if len(selected) != 200:
        raise ValueError("Need 200 old training scenes for clean rehearsal")
    excluded = {row["sha256"] for row in old_manifest["sources"] if row["split"] != "train"}
    paths, provenance, hashes = [], [], set()
    for row in rows:
        if row["split"] != "train":
            continue
        path = source_path(row, dataset, "image")
        checksum = sha256(path)
        if checksum in hashes or checksum in excluded:
            raise ValueError("Duplicate rehearsal/new training image or old holdout leakage")
        hashes.add(checksum)
        paths.append(str(path.resolve()))
        provenance.append({"origin": "occlusion_train", "stem": row["stem"], "image": str(path.resolve()), "sha256": checksum})
    for row in selected:
        path = old_data / "images/train" / (row["stem"] + ".png")
        checksum = sha256(path)
        if checksum != row["sha256"] or checksum in hashes or checksum in excluded:
            raise ValueError("Old training source changed, duplicated or leaked")
        hashes.add(checksum)
        paths.append(str(path.resolve()))
        provenance.append({"origin": "old_train_only", "stem": row["stem"], "image": str(path.resolve()), "sha256": checksum})
    config = yaml.safe_load((dataset / "dataset.yaml").read_text(encoding="utf-8"))
    expected = yaml.safe_load((ROOT / "configs/demo_classes.yaml").read_text(encoding="utf-8"))["names"]
    names = config["names"]
    names = {i: name for i, name in enumerate(names)} if isinstance(names, list) else names
    if names != expected or len(names) != 20:
        raise ValueError("Occlusion dataset must retain the exact 20-class order and names")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    train_list = OUTPUT / "training_train_images.txt"
    data_yaml = OUTPUT / "training_data.yaml"
    if train_list.exists() or data_yaml.exists():
        raise RuntimeError("Mixture artifacts already exist; refusing to overwrite a prior experiment")
    train_list.write_text("\n".join(paths) + "\n", encoding="utf-8")
    data_yaml.write_text(yaml.safe_dump({"path": str(ROOT), "train": str(train_list.resolve()),
                                       "val": str((dataset / "images/val").resolve()), "nc": 20, "names": names},
                                      sort_keys=False), encoding="utf-8")
    save_json(OUTPUT / "training_sources.json", {"seed": SEED, "dataset": str(dataset.resolve()), "dataset_counts": dict(counts),
                                                 "new_train": 320, "old_train": 200, "total": len(paths),
                                                 "heldout_policy": "Old validation/probes are excluded from rehearsal. New validation is used for selection; new test pixels remain unopened until selection is locked.",
                                                 "sources": provenance})
    return data_yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=DATA)
    ap.add_argument("--baseline", type=Path, default=BASELINE)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--max-seconds", type=int, default=420)
    ap.add_argument("--pilot-approved", action="store_true", help="Confirm the coordinating task approved the pilot images and released the GPU")
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.epochs <= 15 or not 30 <= args.max_seconds <= 420:
        ap.error("Use 1..15 epochs and 30..420 seconds")
    if not args.prepare_only and not args.pilot_approved:
        ap.error("Training waits for pilot-quality approval and GPU release; pass --pilot-approved only after that gate")
    setup_offline()
    baseline_sha = sha256(args.baseline)
    data_yaml = prepare_mixture(args.dataset)
    if args.prepare_only:
        print(data_yaml)
        return
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        raise RuntimeError("GPU 0 is unavailable; no CPU fallback or environment installation")
    model = YOLO(str(args.baseline), task="segment")
    started = time.monotonic()
    observed_batches = set()
    limit_triggered = False
    def epoch_guard(trainer):
        current_batch = int(trainer.batch_size)
        observed_batches.add(current_batch)
        # Ultralytics halves the batch after a first-epoch OOM. Permit 8 -> 4 only.
        if current_batch not in (8, 4):
            raise RuntimeError("OOM retry exhausted: only batch 8 then batch 4 are permitted")
        if time.monotonic() - started >= args.max_seconds:
            trainer.stop = True
    def bound(trainer):
        nonlocal limit_triggered
        if time.monotonic() - started >= args.max_seconds:
            limit_triggered = True
            trainer.stop = True
    model.add_callback("on_train_epoch_start", epoch_guard)
    model.add_callback("on_train_batch_end", bound)
    config = dict(data=str(data_yaml), epochs=args.epochs, patience=5, imgsz=640, batch=8, device="0", amp=True,
                  workers=0, cache=False, pretrained=True, project=str(OUTPUT), name="training_run", exist_ok=False,
                  optimizer="AdamW", lr0=.0003, lrf=.2, warmup_epochs=1.0, warmup_bias_lr=.0003,
                  weight_decay=.0005, mosaic=0.0, mixup=0.0, copy_paste=0.0, close_mosaic=0,
                  degrees=8.0, translate=.05, scale=.15, seed=SEED, deterministic=True, plots=True,
                  save=True, save_period=-1, verbose=False)
    save_json(OUTPUT / "training_requested_config.json", dict(config, baseline=str(args.baseline), baseline_sha256=baseline_sha,
                                                               max_training_seconds=args.max_seconds,
                                                               approval_gate="pilot reviewed, dataset complete, GPU released"))
    try:
        model.train(**config)
    except Exception as error:
        save_json(OUTPUT / "training_failure.json", {"error": str(error), "type": type(error).__name__,
                                                     "elapsed_s": time.monotonic() - started,
                                                     "observed_batches": sorted(observed_batches), "baseline_preserved": sha256(args.baseline) == baseline_sha})
        raise
    elapsed = time.monotonic() - started
    candidates = [Path(model.trainer.best), Path(model.trainer.last)]
    completed_epochs = int(model.trainer.epoch) + 1
    if not all(path.is_file() for path in candidates):
        raise RuntimeError("Training did not produce both best/last checkpoints")
    if sha256(args.baseline) != baseline_sha:
        raise RuntimeError("Original pair checkpoint changed")
    save_json(OUTPUT / "training_completed.json", {"epochs_reached": completed_epochs, "time_limit_triggered": limit_triggered,
                                                  "training_call_elapsed_s": elapsed,
                                                  "timing_note": "Batch updates are bounded; final validation/plots may add wrap-up time.",
                                                  "observed_batches": sorted(observed_batches), "baseline_sha256": baseline_sha,
                                                  "candidates": [str(path) for path in candidates]})
    del model
    torch.cuda.empty_cache()
    validate_and_select(candidates, args.dataset, args.baseline)
    final_test(args.dataset, args.baseline)
    if sha256(args.baseline) != baseline_sha:
        raise RuntimeError("Original pair checkpoint changed during evaluation")
    print("Finished bounded training, validation selection and final test after selection. Original pair checkpoint retained on disk.", flush=True)


if __name__ == "__main__":
    main()
