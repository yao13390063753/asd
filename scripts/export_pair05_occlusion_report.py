"""Export fixed-test synthetic diagnostics; never select or tune a model."""
from collections import Counter
import json
from pathlib import Path
import shutil

from evaluate_pair05_occlusion import (ROOT, DATA, OUTPUT, CONFIDENCE, MASK_IOU, load_occlusion_split,
                                        match_masks, scores, setup_offline, sha256, save_json)

PUBLIC = ROOT / "reports/pair05_occlusion"


def chosen_cases(examples):
    def errors(row):
        return sum(v.get("fp", 0) + v.get("fn", 0) for v in row["counts"].values())
    failed = sorted((r for r in examples if errors(r)), key=lambda r: (-errors(r), r["stem"]))
    success = [r for r in examples if r["both_matched"] and not errors(r)]
    result = {}
    for name, pool in (("failure", failed), ("success", success)):
        chosen, used = [], set()
        for band in ("extreme_occlusion", "heavy_occlusion", "moderate_occlusion", "low_occlusion"):
            match = next((r for r in pool if r["frame_band"] == band), None)
            if match is not None:
                chosen.append(match)
                used.add(match["stem"])
        for row in pool:
            if len(chosen) >= 4:
                break
            if row["stem"] not in used:
                chosen.append(row)
                used.add(row["stem"])
        result[name] = chosen[:4]
    return result


def annotation(frame, targets, classes, confidences, masks, case):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    left, right = frame.copy(), frame.copy()
    colors = {4: (220, 140, 30), 5: (40, 90, 230)}
    for pane, objects in ((left, [(t["class_id"], t["mask"], None) for t in targets]),
                          (right, [(c, masks[i], confidences[i]) for i, c in enumerate(classes) if i < len(masks)])):
        for cls, mask, confidence in objects:
            color = np.array(colors[cls])
            pane[mask] = (.77 * pane[mask] + .23 * color).astype(np.uint8)
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(pane, contours, -1, tuple(int(x) for x in color), 2)
            yy, xx = np.where(mask)
            if len(xx):
                label = f"{cls + 1:02d}" + (f" {confidence:.2f}" if confidence is not None else " GT")
                cv2.putText(pane, label, (int(xx.min()), max(18, int(yy.min()) - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                            .55, tuple(int(x) for x in color), 2)
    image = Image.fromarray(cv2.cvtColor(np.hstack([left, right]), cv2.COLOR_BGR2RGB))
    tile = Image.new("RGB", (image.width, image.height + 70), (245, 245, 245))
    tile.paste(image, (0, 70))
    draw = ImageDraw.Draw(tile)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
    total = Counter()
    for value in case["counts"].values():
        total.update(value)
    draw.text((10, 4), f"SYNTHETIC TEST | {case['stem']} | {case['state']} | {case['frame_band']}", font=font, fill=(15, 15, 15))
    draw.text((10, 27), f"TP={total['tp']}  FP={total['fp']}  FN={total['fn']} | conf=0.35, visible-mask IoU>=0.5", font=font, fill=(15, 15, 15))
    draw.text((10, 49), "GT visible masks (evaluation only)", font=font, fill=(15, 15, 15))
    draw.text((650, 49), "MODEL predictions (image input only)", font=font, fill=(15, 15, 15))
    return tile


def main():
    setup_offline()
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    from PIL import Image

    selection_path = OUTPUT / "evaluation_selection.json"
    test_path = OUTPUT / "evaluation_final_test.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    test = json.loads(test_path.read_text(encoding="utf-8"))
    if sha256(selection_path) != test["selection_sha256"]:
        raise RuntimeError("Frozen selection provenance changed")
    weights = ROOT / "final_results/pair05_occlusion_best.pt"
    if not weights.exists():
        weights = Path(selection["selected_weights"])
    if sha256(weights) != selection["selected_sha256"]:
        raise RuntimeError("Visual export weights differ from frozen selection")
    PUBLIC.mkdir(parents=True, exist_ok=True)
    records = load_occlusion_split(DATA, "test")
    cases = chosen_cases(test["selected"]["examples"])
    wanted = {case["stem"]: case for group in cases.values() for case in group}
    all_cases = {case["stem"]: case for case in test["selected"]["examples"]}
    model = YOLO(str(weights), task="segment")
    confusion = np.zeros((3, 3), dtype=int)
    reproduced, visuals = Counter(), {}
    for offset in range(0, len(records), 8):
        group = records[offset:offset + 8]
        outputs = model.predict(source=[r["image"] for r in group], conf=CONFIDENCE, iou=.7, classes=[4, 5],
                                retina_masks=True, imgsz=640, device="0", batch=8, verbose=False, max_det=100)
        for record, result in zip(group, outputs):
            classes = result.boxes.cls.cpu().numpy().astype(int).tolist() if result.boxes is not None else []
            confidences = result.boxes.conf.cpu().numpy().tolist() if result.boxes is not None else []
            masks = result.masks.data.cpu().numpy() > .5 if result.masks is not None else []
            counts, _ = match_masks(classes, masks, record["targets"])
            reproduced.update(counts[4] + counts[5])
            expected = all_cases[record["stem"]]["counts"]
            if any(dict(counts[c]) != expected[str(c + 1)] for c in (4, 5)):
                raise RuntimeError("Fixed-test prediction changed on " + record["stem"])
            # Confusion matrix matching is class-agnostic, unlike the official per-class TP/FP/FN.
            pairs = []
            for pred, mask in enumerate(masks):
                for gt, target in enumerate(record["targets"]):
                    union = int(np.count_nonzero(mask | target["mask"]))
                    overlap = int(np.count_nonzero(mask & target["mask"])) / union if union else 0
                    if overlap >= MASK_IOU:
                        pairs.append((overlap, pred, gt))
            used_pred, used_gt = set(), set()
            for overlap, pred, gt in sorted(pairs, reverse=True):
                if pred not in used_pred and gt not in used_gt:
                    used_pred.add(pred)
                    used_gt.add(gt)
                    confusion[record["targets"][gt]["class_id"] - 4, classes[pred] - 4] += 1
            for pred, cls in enumerate(classes):
                if pred not in used_pred:
                    confusion[2, cls - 4] += 1
            for gt, target in enumerate(record["targets"]):
                if gt not in used_gt:
                    confusion[target["class_id"] - 4, 2] += 1
            if record["stem"] in wanted:
                visuals[record["stem"]] = annotation(cv2.imread(record["image"]), record["targets"], classes,
                                                      confidences, masks, wanted[record["stem"]])
    del model
    torch.cuda.empty_cache()
    print("GPU inference complete; fixed-test counts reproduced exactly.", flush=True)
    for category, group in cases.items():
        montage = Image.new("RGB", (1280, max(1, (len(group) + 1) // 2) * 355), (235, 235, 235))
        for index, case in enumerate(group):
            tile = visuals[case["stem"]]
            montage.paste(tile.resize((640, 355)), ((index % 2) * 640, (index // 2) * 355))
            if category == "failure":
                tile.save(PUBLIC / f"failure_{index + 1:02d}.jpg", quality=94)
        montage.save(PUBLIC / (category + "_montage.jpg"), quality=94)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(6.2, 5.2))
    plot = axis.imshow(confusion, cmap="Blues")
    for row in range(3):
        for col in range(3):
            axis.text(col, row, str(confusion[row, col]) if (row, col) != (2, 2) else "-", ha="center", va="center",
                      color="white" if confusion[row, col] > confusion.max() / 2 else "black", fontsize=15)
    axis.set(xticks=range(3), yticks=range(3), xticklabels=["05", "06", "Unmatched GT"],
             yticklabels=["05", "06", "Unmatched prediction"], xlabel="Predicted class", ylabel="True class",
             title="Selected model: synthetic test confusion\nClass-agnostic mask IoU matching >= 0.5")
    fig.colorbar(plot, ax=axis, label="Count")
    fig.tight_layout()
    fig.savefig(PUBLIC / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    chosen = next(row for row in selection["candidates"] if row["weights"] == selection["selected_weights"])
    def compact(report):
        return {k: v for k, v in report.items() if k not in ("examples", "weights")}
    summary = {"schema_version": 1, "synthetic_only": True, "selected_checkpoint": "final_results/pair05_occlusion_best.pt",
               "selected_checkpoint_sha256": selection["selected_sha256"], "baseline_checkpoint": "final_results/pair05_best.pt",
               "protocol": test["protocol"], "selection_checks": chosen["selection_checks"],
               "validation": {"baseline": compact(selection["baseline"]["validation"]), "selected": compact(chosen["validation"])},
               "old_validation": {"baseline": compact(selection["baseline"]["old_validation"]), "selected": compact(chosen["old_validation"])},
               "test": {"baseline": compact(test["baseline"]), "selected": compact(test["selected"])},
               "training": json.loads((OUTPUT / "training_completed.json").read_text()),
               "source_report_hashes": {"evaluation_selection.json": sha256(selection_path), "evaluation_final_test.json": sha256(test_path)},
               "confusion_matrix": {"rows": ["05", "06", "unmatched_prediction"], "columns": ["05", "06", "unmatched_gt"],
                                    "counts": confusion.tolist(), "matching": "Greedy descending maskIoU>=.5 ignoring class; official TP/FP/FN remains classwise."},
               "visual_reproduction": {"matches_fixed_test_counts": True, "actual_counts": scores(reproduced)},
               "limitations": ["Procedural stylized CG hands; no real-camera accuracy claim.", "Segmentation only; rotation/connection accuracy was not evaluated.",
                               "Heavy/extreme occlusion still causes misses; small subgroups have limited evidence.",
                               "Old-clean class05 recall fell from33/36 to30/36 while precision increased; aggregate old-clean F1 improved.",
                               "Training curves are standard YOLO validation metrics, distinct from fixed-threshold selection metrics.",
                               "Sixteen small/disconnected polygon approximations had IoU<.98; raw visible masks define evaluation."]}
    summary["training"].pop("candidates", None)
    save_json(PUBLIC / "selected_summary.json", summary)
    config = json.loads((OUTPUT / "training_requested_config.json").read_text())
    for key, value in list(config.items()):
        if isinstance(value, str) and value.startswith(str(ROOT)):
            config[key] = Path(value).relative_to(ROOT).as_posix()
    save_json(PUBLIC / "training_config.json", config)
    shutil.copy2(OUTPUT / "training_run/results.csv", PUBLIC / "training_results.csv")
    shutil.copy2(OUTPUT / "training_run/results.png", PUBLIC / "training_curves.png")
    save_json(PUBLIC / "visual_provenance.json", {"synthetic_only": True, "source_dataset": "data/pair05_occlusion_v1",
              "source_split": "test", "selection_frozen_before_test": True, "model_sha256": selection["selected_sha256"],
              "source_report_sha256": sha256(test_path), "case_choice": "Post-evaluation visualization only: errors first with band coverage; successes require both matches and no FP/FN. No model/threshold changes.",
              "files": {f"failure_{index + 1:02d}.jpg": case["stem"] for index, case in enumerate(cases["failure"])},
              "montages": {category + "_montage.jpg": [row["stem"] for row in group] for category, group in cases.items()},
              "gt_overlay_note": "GT masks are shown only for diagnostic comparison; predictor receives image pixels only."})
    save_json(PUBLIC / "SHA256.json", {p.name: sha256(p) for p in sorted(PUBLIC.iterdir()) if p.is_file() and p.name != "SHA256.json"})
    if sha256(selection_path) != test["selection_sha256"]:
        raise RuntimeError("Frozen selection unexpectedly modified")
    print(json.dumps({"report_directory": str(PUBLIC), "confusion": confusion.tolist(), "files": sorted(p.name for p in PUBLIC.iterdir())}), flush=True)


if __name__ == "__main__":
    main()
