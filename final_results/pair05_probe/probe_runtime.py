"""Six local full-frame smoke probes, no GT class/mask/pose inputs to runtime."""
from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from cad_pose_runtime import CadPoseRuntime
from cad_pose_demo import render_preview


def main():
    output = Path(__file__).resolve().parent
    manifest = json.loads((output / "inputs/manifest.json").read_text(encoding="utf-8"))
    device = "0" if torch.cuda.is_available() else "cpu"
    started = time.perf_counter()
    runtime = CadPoseRuntime(ROOT / "final_results/best.pt",
                             ROOT / "final_results/rotation_regressor_v4_occlusion_best.pt", device=device)
    rows = []
    tiles = []
    for example in manifest["examples"][:6]:
        frame = cv2.imread(str(output / "inputs" / (example["stem"] + ".png")))
        if frame is None:
            raise RuntimeError("Unreadable input: " + example["stem"])
        matrix = np.asarray(example["K"], dtype=np.float64)
        # Only image and its camera K enter the predictor. No GT geometry/labels.
        observations, stats = runtime.predict(frame, matrix, conf=0.35, max_instances=8)
        canvas, records = render_preview(frame, observations, runtime.box_points, matrix,
                                          np.array([0, 0, frame.shape[1], frame.shape[0]]),
                                          False, 0.0, 0.35, stats, False,
                                          epoch=runtime.checkpoint_info.get("epoch", "?"))
        row = {"stem": example["stem"], "source": example,
               "stats": stats, "predictions": records,
               "predicted_classes_1based": [int(item["class_id"]) + 1 for item in observations],
               "pose_count": sum(item["pose"] is not None for item in observations),
               "note": "Render labels only describe source composition; no matching/accuracy metric is claimed."}
        rows.append(row)
        cv2.imwrite(str(output / (example["stem"] + "_predictions.jpg")), canvas)
        (output / (example["stem"] + "_predictions.json")).write_text(json.dumps(row, indent=2), encoding="utf-8")
        tile = Image.fromarray(cv2.cvtColor(canvas[:710, :640], cv2.COLOR_BGR2RGB)).resize((480, 532))
        pane = Image.new("RGB", (480, 590), (245, 245, 245))
        pane.paste(tile, (0, 58))
        draw = ImageDraw.Draw(pane)
        draw.text((8, 5), example["stem"], fill=(15, 15, 15))
        draw.text((8, 22), "source=" + str(example["synthetic_instances_1based"]), fill=(15, 15, 15))
        draw.text((8, 39), "pred=" + str(row["predicted_classes_1based"]) + " poses=" + str(row["pose_count"]), fill=(15, 15, 15))
        tiles.append(pane)
        print(json.dumps({"stem": row["stem"], "source": example["synthetic_instances_1based"],
                          "predicted": row["predicted_classes_1based"], "poses": row["pose_count"],
                          "reasons": [item["reason"] for item in observations], "inference_ms": stats["inference_ms"]}), flush=True)
    report = {"device": device, "gpu": torch.cuda.get_device_name(0) if device == "0" else None,
              "elapsed_s": time.perf_counter() - started,
              "checkpoint_info": runtime.checkpoint_info,
              "conf": 0.35, "ground_truth_inputs": [],
              "camera_intrinsics_source": "synthetic_render_metadata",
              "total_detections": sum(len(r["predictions"]) for r in rows),
              "total_poses": sum(r["pose_count"] for r in rows), "examples": rows,
              "limitations": ["Six selected synthetic examples are not a dataset accuracy estimate.",
                               "Pose count measures solver acceptance, not orientation or position accuracy.",
                               "No physical-camera or connection-state recognition tested.",
                               "Physical CAD scale and connector geometry remain unverified."]}
    (output / "runtime_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    sheet = Image.new("RGB", (1440, 1180), (30, 30, 30))
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % 3) * 480, (index // 3) * 590))
    sheet.save(output / "prediction_contact_sheet.jpg", quality=94)
    print(json.dumps({k: report[k] for k in ("elapsed_s", "total_detections", "total_poses")}), flush=True)


if __name__ == "__main__":
    main()
