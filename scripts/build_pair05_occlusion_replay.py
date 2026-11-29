"""Render a bounded, explicitly synthetic hand-occlusion video for model replay.

The replay UI reads only video pixels and camera intrinsics. The geometric
labels in this manifest are never passed to the inference runtime.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def has_pair_and_hand(metadata: dict) -> bool:
    """Accept scene structure only; never inspect visibility or model predictions."""
    instances = metadata.get("instances", [])
    return (bool(metadata.get("has_hand")) and len(instances) == 2
            and {(item.get("class_id"), item.get("mask_id")) for item in instances} == {(4, 1), (5, 2)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-per-scene", type=int, default=36)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--output", type=Path, default=ROOT / "final_results/pair05_occlusion/replay")
    args = parser.parse_args()
    if not 8 <= args.frames_per_scene <= 60 or not 5 <= args.fps <= 20:
        parser.error("Use8..60 frames per scene and5..20 fps")
    output = args.output if args.output.is_absolute() else ROOT / args.output
    video_path = output / "synthetic_hand_occlusion.avi"
    if video_path.exists():
        raise SystemExit("Replay already exists; choose another output rather than overwrite it")
    output.mkdir(parents=True, exist_ok=True)
    from generate_pair05_occlusion import PairOcclusionRenderer

    renderer = PairOcclusionRenderer(size=640)
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), args.fps, (640, 640))
    if not writer.isOpened():
        renderer.close()
        raise RuntimeError("Cannot create synthetic replay video")
    manifest = {"source": "synthetic_procedural_hand_replay", "contains_real_camera_frames": False,
                "used_for_training_or_model_selection": False, "frame_source": "pyrender_depth_buffer",
                "fps": args.fps, "width": 640, "height": 640, "completed": False, "scenes": [],
                "required_class_ids": [4, 5], "visibility_class_order": [4, 5],
                "seed_selection_rule": "first candidate with hand and exactly (class4,mask1)+(class5,mask2); no visibility or model-output filtering",
                "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in (
                    "scripts/build_pair05_occlusion_replay.py", "scripts/generate_pair05_occlusion.py",
                    "scripts/pair05_geometry.py", "configs/pair_05_06.yaml",
                    "data/bricks_corrected/brick_complete_05.stl", "data/bricks_corrected/brick_complete_06.stl")},
                "note": "Stylized hand geometry, not a real recording or an accuracy benchmark. Replay inference receives no GT class/mask/pose/state."}
    frame_index = 0
    try:
        for clip_index, (state, preset) in enumerate((
            ("separated", "pinch_left"), ("near_aligned", "loose_curl"),
            ("contact_mated", "pinch_right"), ("inserted", "open_grasp"),
        )):
            seed = 2026112900 + 700000 + clip_index * 997
            candidates = []
            for _ in range(10):
                probe = renderer.make_scene(seed, state, preset, hand_phase=0.)
                accepted = has_pair_and_hand(probe["metadata"])
                candidates.append({"seed": seed, "has_hand": bool(probe["metadata"]["has_hand"]),
                                   "class_mask_ids": [[item["class_id"], item["mask_id"]] for item in probe["metadata"]["instances"]],
                                   "accepted": accepted})
                if accepted:
                    break
                seed += 1
            else:
                raise RuntimeError("Could not generate both CAD05/CAD06 and a hand within 10 seed candidates")
            clip = {"seed": seed, "state": state, "hand_preset": preset,
                    "first_frame": frame_index, "frames": args.frames_per_scene, "visibility": [],
                    "seed_candidates": candidates, "hand_phases": [],
                    "gt_instances": [{"class_id": item["class_id"], "mask_id": item["mask_id"], "pose": item["pose"]}
                                     for item in probe["metadata"]["instances"]]}
            for index in range(args.frames_per_scene):
                phase = index / max(1, args.frames_per_scene - 1)
                scene = probe if index == 0 else renderer.make_scene(seed, state, preset, hand_phase=phase)
                if not has_pair_and_hand(scene["metadata"]):
                    raise RuntimeError("A replay frame lost a required CAD instance or the hand")
                if not np.allclose(scene["metadata"]["camera"]["K"], renderer.K):
                    raise RuntimeError("Replay camera intrinsics changed")
                for expected, current in zip(clip["gt_instances"], scene["metadata"]["instances"]):
                    if (expected["class_id"] != current["class_id"] or not np.allclose(
                            expected["pose"]["transform_model_m_to_camera_m"],
                            current["pose"]["transform_model_m_to_camera_m"], atol=1e-10)):
                        raise RuntimeError("Hand phase unexpectedly changed the CAD identities or poses")
                writer.write(cv2.cvtColor(scene["image"], cv2.COLOR_RGB2BGR))
                clip["visibility"].append([item["visible_fraction"] for item in scene["metadata"]["instances"]])
                clip["hand_phases"].append(phase)
                frame_index += 1
            manifest["scenes"].append(clip)
            print(f"Rendered {state}: {frame_index} synthetic replay frames", flush=True)
        manifest["completed"] = True
    finally:
        writer.release()
        renderer.close()
        manifest["frame_count"] = frame_index
        (output / "replay_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest["video_sha256"] = hashlib.sha256(video_path.read_bytes()).hexdigest()
    (output / "replay_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    camera = {"camera_matrix": renderer.K.tolist(), "image_width": 640, "image_height": 640,
              "distortion_coefficients": [0, 0, 0, 0, 0], "source": "synthetic_render_camera_not_physical_calibration"}
    (output / "camera.yaml").write_text(yaml.safe_dump(camera, sort_keys=False), encoding="utf-8")
    print(f"Saved {video_path}; {frame_index} CG frames, no real camera used.", flush=True)


if __name__ == "__main__":
    main()
