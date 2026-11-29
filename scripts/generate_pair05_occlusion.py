"""Isolated CAD05/06 data with explicitly stylized, articulated 3D hand occluders.

No downloaded assets, real camera, detector predictions, or old datasets are used.
All geometry is rendered with a depth buffer. Ground truth stays in data files.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pyrender
import trimesh
import yaml

from monocular_geometry import ROOT, load_pose_catalog
from pair05_geometry import load_pair_config, nominal_mating_transform, PairAssemblyEstimator
from silhouette_geometry import load_metric_mesh

STATES = ("separated", "near_aligned", "contact_mated", "inserted", "near_misaligned", "hand_only", "background")
HAND_FAMILIES = {"train": ("open_grasp", "pinch_left", "pinch_right", "loose_curl"),
                 "val": ("spread_diagonal", "side_palm"), "test": ("hook_grasp", "thumb_cross")}
CV_CAMERA_POSE = np.diag([1., -1., -1., 1.])
SEGMENT_COLORS = {1: (255, 0, 0), 2: (0, 255, 0), 3: (0, 0, 255), 4: (255, 255, 0)}


def _json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _rotation(angles) -> np.ndarray:
    return trimesh.transformations.euler_matrix(*angles)[:3, :3]


def _capsule(a, b, radius: float) -> trimesh.Trimesh:
    a, b = np.asarray(a), np.asarray(b)
    length = float(np.linalg.norm(b - a))
    mesh = trimesh.creation.capsule(radius=radius, height=max(length, 1e-6), count=[6, 8])
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    transform = trimesh.geometry.align_vectors([0, 0, 1], (b - a) / max(length, 1e-9))
    transform[:3, 3] = (a + b) / 2
    mesh.apply_transform(transform)
    return mesh


def articulated_hand(rng: np.random.Generator, preset: str) -> tuple[trimesh.Trimesh, trimesh.Trimesh, dict]:
    """Rounded palm, four three-link fingers, opposed three-link thumb, wrist/sleeve."""
    palm = trimesh.creation.icosphere(subdivisions=2, radius=1)
    palm.apply_scale([.0026, .0029, .0008])
    parts = [palm]
    fingers = []
    flex_base = {"open_grasp": .08, "pinch_left": .40, "pinch_right": .40, "loose_curl": .65,
                 "spread_diagonal": .15, "side_palm": .48, "hook_grasp": .85, "thumb_cross": .55}[preset]
    for digit, (x, total) in enumerate(zip([-.0019, -.00065, .00065, .0018], [.0041, .0049, .00455, .0035])):
        base = np.array([x, -.0022, -.00008])
        flex = float(np.clip(flex_base + rng.normal(0, .13), 0, 1.15))
        if preset.startswith("pinch") and digit == 0:
            flex = .12
        splay = (digit - 1.5) * (.17 if preset == "spread_diagonal" else .06) + rng.normal(0, .04)
        joints = [base.tolist()]
        for index, fraction in enumerate([.45, .32, .23]):
            bend = flex * (index + .35)
            if preset == "hook_grasp":
                bend = [0.03, 1.1, 1.4][index] + rng.normal(0, .08)
            direction = np.array([np.sin(splay), -np.cos(bend) * np.cos(splay), -np.sin(bend)])
            end = base + direction * total * fraction
            parts.append(_capsule(base, end, .00044 * (1 - .09 * index) * rng.uniform(.94, 1.06)))
            base = end
            joints.append(base.tolist())
        fingers.append({"name": ("index", "middle", "ring", "little")[digit], "joints_local_m": joints})
    base = np.array([-.0021, .00065, -.0001])
    thumb_joints = [base.tolist()]
    thumb_directions = [(-.8, -.55, -.2), (-.35, -.8, -.45), (.35, -.65, -.65)]
    if preset == "thumb_cross":
        thumb_directions = [(.45, -.75, -.4), (.85, -.35, -.2), (.8, -.2, -.1)]
    if preset == "pinch_right":
        thumb_directions = [(-.5, -.7, -.3), (.65, -.65, -.3), (.9, -.2, -.3)]
    for index, direction in enumerate(thumb_directions):
        direction = np.asarray(direction, dtype=float)
        direction /= np.linalg.norm(direction)
        end = base + direction * [.0017, .0014, .0011][index]
        parts.append(_capsule(base, end, .00055 - .00006 * index))
        base = end
        thumb_joints.append(base.tolist())
    fingers.append({"name": "thumb", "joints_local_m": thumb_joints})
    parts.append(_capsule([0, .0020, 0], [0, .0056, .0001], .00155))
    sleeve = _capsule([0, .0049, .0001], [0, .009, .0004], .0019)
    return trimesh.util.concatenate(parts), sleeve, {"preset": preset, "fingers": fingers, "digit_count": 5,
                                                     "style": "procedural_stylized_not_photoreal"}


def mask_polygon(mask: np.ndarray) -> tuple[np.ndarray | None, dict]:
    """One weakly-simple polygon with zero-width bridges, retaining holes/fragments.

    Like Ultralytics merge_multi_segment, every bridge is traversed in both
    directions. Including RETR_TREE hole rings prevents filling occluding hands.
    The original uint16 mask remains the authoritative evaluation target.
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    rings = [contour[:, 0, :].astype(np.float64) for contour in contours if len(contour) >= 3]
    if not rings:
        return None, {"iou": 0., "extra_pixels": 0, "rings": 0}
    rings.sort(key=lambda ring: abs(cv2.contourArea(ring.astype(np.float32))), reverse=True)
    merged = np.vstack([rings[0], rings[0][:1]])
    for ring in rings[1:]:
        distance = ((merged[:, None] - ring[None]) ** 2).sum(axis=2)
        left, right = np.unravel_index(np.argmin(distance), distance.shape)
        ring = np.roll(ring, -right, axis=0)
        excursion = np.vstack([ring, ring[:1], merged[left:left + 1]])
        merged = np.vstack([merged[:left + 1], excursion, merged[left + 1:]])
    raster = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(raster, [np.rint(merged).astype(np.int32)], 1)
    truth, predicted = mask.astype(bool), raster.astype(bool)
    intersection = np.count_nonzero(truth & predicted)
    union = np.count_nonzero(truth | predicted)
    return merged, {"iou": intersection / max(1, union), "extra_pixels": int(np.count_nonzero(predicted & ~truth)),
                    "rings": len(rings), "points": len(merged)}


class PairOcclusionRenderer:
    def __init__(self, size: int = 640) -> None:
        # Installed pyrender 0.1.45 uses this removed NumPy alias in shadow bounds.
        # Compatibility is confined to this renderer process; no package is edited.
        if not hasattr(np, "infty"):
            np.infty = np.inf
        self.size = int(size)
        self.K = np.array([[720 * size / 640, 0, size / 2], [0, 720 * size / 640, size / 2], [0, 0, 1.]])
        self.renderer = pyrender.OffscreenRenderer(size, size)
        self.catalog = load_pose_catalog()
        self.config = load_pair_config()
        self.trimeshes = {}
        self.bricks = {}
        for class_id in (4, 5):
            vertices, faces = load_metric_mesh(self.catalog[class_id])
            mesh = trimesh.Trimesh(vertices, faces, process=True)
            self.trimeshes[class_id] = mesh
            self.bricks[class_id] = pyrender.Mesh.from_trimesh(mesh, smooth=False,
                material=pyrender.MetallicRoughnessMaterial(baseColorFactor=(.88, .87, .83, 1), roughnessFactor=.65))

    def close(self) -> None:
        self.renderer.delete()

    def make_scene(self, seed: int, state: str, hand_preset: str = "open_grasp",
                   hand_phase: float | None = None, target_band: str | None = None) -> dict:
        if state not in STATES:
            raise ValueError(f"Unknown scene state: {state}")
        rng = np.random.default_rng(int(seed))
        bg = rng.uniform(.18, .75, 3)
        scene = pyrender.Scene(bg_color=np.r_[bg, 1.], ambient_light=np.full(3, rng.uniform(.25, .45)))
        camera = pyrender.IntrinsicsCamera(self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2], znear=.0003, zfar=.1)
        scene.add(camera, pose=CV_CAMERA_POSE)
        light_pose = CV_CAMERA_POSE.copy()
        light_pose[:3, :3] = _rotation([rng.uniform(-.5, .5), rng.uniform(-.6, .6), 0]) @ light_pose[:3, :3]
        scene.add(pyrender.DirectionalLight(color=rng.uniform(.85, 1., 3), intensity=rng.uniform(1.8, 3.2)), pose=light_pose)
        ground = trimesh.creation.box(extents=(.12, .12, .0003))
        ground.apply_translation([0, 0, .035])
        ground_node = scene.add(pyrender.Mesh.from_trimesh(ground, material=pyrender.MetallicRoughnessMaterial(
            baseColorFactor=tuple(bg) + (1.,), roughnessFactor=1.)))
        seg_map = {ground_node: np.zeros(3, dtype=np.uint8)}
        object_nodes = []
        records = []
        depth = {"separated": -.0025, "near_aligned": -.0006, "contact_mated": .00008,
                 "inserted": .0015, "near_misaligned": .0003, "hand_only": 0, "background": 0}[state]
        depth += rng.uniform(-.00004, .00004) if state == "contact_mated" else rng.uniform(-.00012, .00012)
        relative = nominal_mating_transform(self.config, insertion_depth_m=depth)
        if state == "near_misaligned":
            relative[:3, 3] += np.array([.0007, -.0005, .0002])
            relative[:3, :3] = _rotation([.55, .2, 0]) @ relative[:3, :3]
        pose05 = np.eye(4)
        pose05[:3, :3] = _rotation(rng.uniform(-np.pi, np.pi, 3))
        pose06 = pose05 @ relative
        combined = np.vstack([self.trimeshes[4].vertices @ pose05[:3, :3].T,
                              self.trimeshes[5].vertices @ pose06[:3, :3].T + pose06[:3, 3]])
        center = (combined.min(axis=0) + combined.max(axis=0)) / 2
        shift = np.array([rng.uniform(-.001, .001), rng.uniform(-.001, .001), rng.uniform(.016, .025)]) - center
        pose05[:3, 3] += shift
        pose06[:3, 3] += shift
        active = [] if state in ("hand_only", "background") else [4, 5]
        if active and state == "separated" and rng.random() < .45:
            active = [int(rng.choice([4, 5]))]
        for class_id in active:
            pose = pose05 if class_id == 4 else pose06
            material = self.bricks[class_id].primitives[0].material
            shade = rng.uniform(.74, .98)
            material.baseColorFactor = (shade, shade * rng.uniform(.96, 1.), shade * rng.uniform(.92, 1.), 1.)
            node = scene.add(self.bricks[class_id], pose=pose)
            mask_id = class_id - 3
            seg_map[node] = np.array(SEGMENT_COLORS[mask_id], np.uint8)
            object_nodes.append((class_id, mask_id, node, pose))
            records.append({"class_id": class_id, "mask_id": mask_id, "name": self.catalog[class_id]["name"],
                            "pose": {"transform_model_m_to_camera_m": pose.tolist(),
                                     "rotation_matrix": pose[:3, :3].tolist(), "translation_m": pose[:3, 3].tolist()}})
        has_hand = state == "hand_only" or (state != "background" and rng.random() < .92)
        hand_info = None
        if has_hand:
            hand, sleeve, hand_info = articulated_hand(rng, hand_preset)
            skin_palette = np.array([[.78, .53, .37], [.56, .34, .22], [.92, .71, .55], [.37, .20, .13], [.67, .43, .28]])
            skin = np.clip(skin_palette[int(rng.integers(len(skin_palette)))] * rng.uniform(.9, 1.08), .05, .98)
            angle = rng.uniform(-.45, .45)
            if hand_preset in ("side_palm", "pinch_right"):
                angle += np.pi / 2
            elif hand_preset in ("spread_diagonal", "thumb_cross"):
                angle -= .75
            transform = np.eye(4)
            transform[:3, :3] = _rotation([rng.uniform(-.15, .15), rng.uniform(-.18, .18), angle])
            target_depth = float(min(pose05[2, 3], pose06[2, 3]))
            nearest_brick = float(min((self.trimeshes[i].vertices @ p[:3, :3].T + p[:3, 3])[:, 2].min()
                                      for i, p in ((4, pose05), (5, pose06))))
            rotated_skin = hand.vertices @ transform[:3, :3].T
            # Place all hand surfaces in front of the bricks: occlusion without
            # inventing interpenetrating fingers or a physics-based grasp.
            hand_z = nearest_brick - float(rotated_skin[:, 2].max()) - .00035
            xy = np.array([rng.uniform(-.0038, .0038), rng.uniform(.0016, .0058)])
            if hand_phase is not None:
                xy[0] = -.007 + .014 * float(np.clip(hand_phase, 0, 1))
            if state == "hand_only":
                xy = np.array([0., .0017])
                hand_z = target_depth - .001
            transform[:3, 3] = [*xy, max(.009, hand_z)]
            skin_node = scene.add(pyrender.Mesh.from_trimesh(hand, smooth=True, material=pyrender.MetallicRoughnessMaterial(
                baseColorFactor=tuple(skin) + (1.,), roughnessFactor=.92)), pose=transform)
            sleeve_color = rng.uniform(.05, .50, 3)
            sleeve_node = scene.add(pyrender.Mesh.from_trimesh(sleeve, smooth=True, material=pyrender.MetallicRoughnessMaterial(
                baseColorFactor=tuple(sleeve_color) + (1.,), roughnessFactor=1.)), pose=transform)
            seg_map[skin_node] = np.array(SEGMENT_COLORS[3], np.uint8)
            seg_map[sleeve_node] = np.array(SEGMENT_COLORS[4], np.uint8)
            hand_info.update(transform_local_m_to_camera_m=transform.tolist(), skin_rgb=skin.tolist(), sleeve_rgb=sleeve_color.tolist())
        amodal = {}
        for class_id, mask_id, _, pose in object_nodes:
            isolated = pyrender.Scene(bg_color=[0, 0, 0, 0])
            isolated.add(camera, pose=CV_CAMERA_POSE)
            node = isolated.add(self.bricks[class_id], pose=pose)
            full, _ = self.renderer.render(isolated, flags=pyrender.RenderFlags.SEG,
                                           seg_node_map={node: np.array(SEGMENT_COLORS[mask_id], np.uint8)})
            amodal[mask_id] = np.all(full[:, :, :3] == SEGMENT_COLORS[mask_id], axis=2)
        band_ranges = {"low": (.85, 1.01), "moderate": (.50, .85), "heavy": (.15, .50), "extreme": (0., .15)}
        controlled_hand = bool(target_band and has_hand and active and hand_phase is None)
        attempts = range(4 if controlled_hand else 1)
        side = -1 if int(seed) % 2 else 1
        hand_offset = {"low": .011, "moderate": .0038, "heavy": .0025, "extreme": 0.}.get(target_band, 0.)
        inside, outside = 0., .014
        if controlled_hand:
            transform[1, 3] = rng.uniform(-.0008, .0015)
        best = None
        for attempt in attempts:
            if controlled_hand and attempt == 3 and target_band != "extreme" and best[0] >= 1:
                hand_offset = .014  # bounded safety fallback: do not swamp positives with hidden targets
            if controlled_hand:
                transform[0, 3] = side * hand_offset
                scene.set_pose(skin_node, pose=transform)
                scene.set_pose(sleeve_node, pose=transform)
            segmentation, _ = self.renderer.render(scene, flags=pyrender.RenderFlags.SEG, seg_node_map=seg_map)
            # Full RGB codes prevent MSAA hand-edge values becoming object IDs.
            codes = np.zeros((self.size, self.size), np.uint8)
            for code, color in SEGMENT_COLORS.items():
                codes[np.all(segmentation[:, :, :3] == color, axis=2)] = code
            fractions = [np.count_nonzero(codes == mask_id) / max(1, amodal[mask_id].sum()) for mask_id in amodal]
            minimum_visibility = min(fractions, default=1.)
            low, high = band_ranges.get(target_band, (0., 1.01))
            score = max(low - minimum_visibility, minimum_visibility - high + 1e-6, 0.)
            if target_band and target_band != "extreme" and minimum_visibility < .15:
                score += 1
            if best is None or score < best[0]:
                best = (score, codes.copy(), transform.copy() if has_hand else None)
            if score == 0:
                break
            if minimum_visibility < low:
                inside = hand_offset
            else:
                outside = hand_offset
            hand_offset = (inside + outside) / 2
        codes = best[1]
        if has_hand:
            transform = best[2]
            scene.set_pose(skin_node, pose=transform)
            scene.set_pose(sleeve_node, pose=transform)
            hand_info["transform_local_m_to_camera_m"] = transform.tolist()
        rgb, _ = self.renderer.render(scene, flags=pyrender.RenderFlags.SHADOWS_DIRECTIONAL)
        mask = np.where((codes == 1) | (codes == 2), codes, 0).astype(np.uint16)
        occluders = np.where((codes == 3) | (codes == 4), codes, 0).astype(np.uint8)
        for record in records:
            mask_id = record["mask_id"]
            visible = mask == mask_id
            visible_pixels, amodal_pixels = int(visible.sum()), int(amodal[mask_id].sum())
            record.update(visible_pixels=visible_pixels, amodal_pixels=amodal_pixels,
                          visible_fraction=visible_pixels / max(1, amodal_pixels),
                          occlusion_fraction=1 - visible_pixels / max(1, amodal_pixels))
        # Sensor noise changes RGB only; labels remain the exact unblurred depth masks.
        rgb = np.clip(rgb.astype(np.float32) + rng.normal(0, rng.uniform(.2, 1.6), rgb.shape), 0, 255).astype(np.uint8)
        geometry = None
        connected = False
        if len(active) == 2:
            measures = PairAssemblyEstimator()._measure(pose05, pose06)
            geometry = min(measures, key=lambda item: item["radial_error_m"] + item["axis_angle_deg"] * .00005)
            connected = (geometry["axis_angle_deg"] <= 12 and geometry["radial_error_m"] <= .00012
                         and -.00005 <= geometry["insertion_depth_m"] <= .00215)
        connection = "connected" if connected else ("disconnected" if len(active) == 2 else "unknown")
        # Visual interface visibility is separately recorded; geometry truth is
        # not equivalent to being able to infer contact through an opaque hand.
        tip = np.asarray(self.config["models"]["4"]["connector"]["origin_model_m"])
        tip_camera = pose05[:3, :3] @ tip + pose05[:3, 3]
        tip_pixel = self.K @ tip_camera
        tip_pixel = tip_pixel[:2] / tip_pixel[2]
        region = np.zeros((self.size, self.size), np.uint8)
        cv2.circle(region, tuple(np.rint(tip_pixel).astype(int)), max(5, self.size // 40), 1, -1)
        occluded_interface = float(np.count_nonzero((occluders > 0) & (region > 0)) / max(1, region.sum()))
        observable = connection if occluded_interface < .35 and all(r["visible_fraction"] >= .20 for r in records) else "unknown"
        metadata = {"schema_version": "pair05_occlusion_v1", "scene_id": f"scene_{seed}", "seed": int(seed),
                    "state": state, "hand_preset": hand_preset, "has_hand": has_hand, "hand_only": state == "hand_only",
                    "camera": {"K": self.K.tolist(), "width": self.size, "height": self.size,
                               "fx": float(self.K[0, 0]), "fy": float(self.K[1, 1]), "cx": self.size / 2, "cy": self.size / 2},
                    "instances": records, "hand": hand_info, "connection_label": connection,
                    "target_visibility_band": target_band, "hand_placement_attempts": attempt + 1,
                    "observable_connection_label": observable, "interface_hand_occlusion_fraction": occluded_interface,
                    "connection_geometry": geometry, "occluder_ids": {"3": "hand", "4": "sleeve"},
                    "physical_scale_verified": False, "style": "procedural_stylized_not_photoreal",
                    "ground_truth_use": "labels_and_evaluation_only_never_inference_input"}
        return {"image": rgb, "mask": mask, "occluder_mask": occluders, "amodal_masks": amodal, "metadata": metadata}


def save_sample(root: Path, split: str, scene: dict) -> dict:
    metadata = scene["metadata"]
    stem = f"{split}_{metadata['seed']}"
    paths = {key: f"{folder}/{split}/{stem}.{extension}" for key, folder, extension in
             (("image", "images", "png"), ("mask", "masks", "png"), ("occluder_mask", "occluders", "png"),
              ("meta", "meta", "json"), ("label", "labels", "txt"))}
    for relative in paths.values():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing generated sample: {path}")
    cv2.imwrite(str(root / paths["image"]), cv2.cvtColor(scene["image"], cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(root / paths["mask"]), scene["mask"])
    cv2.imwrite(str(root / paths["occluder_mask"]), scene["occluder_mask"])
    lines = []
    amodal_paths = {}
    for record in metadata["instances"]:
        mask_id = record["mask_id"]
        relative = f"amodal/{split}/{stem}_instance{mask_id}.png"
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / relative), scene["amodal_masks"][mask_id].astype(np.uint8) * 255)
        amodal_paths[str(mask_id)] = relative
        polygon, quality = mask_polygon(scene["mask"] == mask_id)
        record["label_polygon_quality"] = quality
        record["yolo_labelled"] = bool(polygon is not None and record["visible_pixels"] >= 24)
        if record["yolo_labelled"]:
            height, width = scene["mask"].shape
            normalized = polygon / np.array([width, height])
            lines.append(str(record["class_id"]) + " " + " ".join(f"{value:.8f}" for value in normalized.ravel()))
    (root / paths["label"]).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    metadata.update(split=split, paths={**paths, "amodal": amodal_paths})
    _json(root / paths["meta"], metadata)
    sha = {key: hashlib.sha256((root / paths[key]).read_bytes()).hexdigest() for key in ("image", "mask", "meta", "label")}
    return {"stem": stem, "split": split, **paths, "amodal": amodal_paths, "state": metadata["state"],
            "seed": metadata["seed"], "scene_id": metadata["scene_id"], "has_hand": metadata["has_hand"],
            "hand_only": metadata["hand_only"], "hand_preset": metadata["hand_preset"],
            "visible_fractions": [record["visible_fraction"] for record in metadata["instances"]], "sha256": sha}


def generate(output: Path, counts: dict[str, int], pilot: bool = False, seconds_limit: float = 300) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    if (output / "sources.json").exists():
        previous = json.loads((output / "sources.json").read_text(encoding="utf-8"))
        if previous.get("sources", []) if isinstance(previous, dict) else previous:
            raise FileExistsError("Existing manifest is immutable; choose a fresh output directory")
    renderer = PairOcclusionRenderer()
    entries = []
    started = time.perf_counter()
    states = ("separated", "contact_mated", "inserted", "near_aligned", "near_misaligned",
              "inserted", "contact_mated", "hand_only", "separated", "background")
    band_cycle = ("low", "moderate", "heavy", "low", "moderate", "extreme", "moderate", "heavy", "low", "moderate")
    try:
        for split, count in counts.items():
            offset = {"train": 100000, "val": 200000, "test": 300000, "pilot": 900000}[split]
            families = HAND_FAMILIES.get(split, tuple(preset for values in HAND_FAMILIES.values() for preset in values))
            brick_index = 0
            for index in range(count):
                if time.perf_counter() - started > seconds_limit:
                    raise TimeoutError("Bounded generation time exceeded; partial split is not training-ready")
                seed = 2026112900 + offset + index * 997
                state = states[index % len(states)]
                band = None if state in ("hand_only", "background") else band_cycle[brick_index % len(band_cycle)]
                brick_index += band is not None
                scene = renderer.make_scene(seed, state, families[index % len(families)], target_band=band)
                entries.append(save_sample(output, split, scene))
                if pilot:
                    preview = ROOT / "final_results/pair05_occlusion"
                    preview.mkdir(parents=True, exist_ok=True)
                    rgb = cv2.cvtColor(scene["image"], cv2.COLOR_RGB2BGR)
                    annotated = rgb.copy()
                    for mask_id, color in ((1, (255, 220, 40)), (2, (20, 150, 255))):
                        contours, _ = cv2.findContours((scene["mask"] == mask_id).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(annotated, contours, -1, color, 2)
                    cv2.putText(annotated, f"{state} / {scene['metadata']['hand_preset']}", (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (30, 20, 255), 2)
                    cv2.imwrite(str(preview / f"preview_{index:02d}.jpg"), np.hstack([rgb, annotated]))
                if index % 20 == 0:
                    print(json.dumps({"split": split, "done": index + 1, "target": count,
                                      "elapsed_s": round(time.perf_counter() - started, 2)}), flush=True)
    finally:
        renderer.close()
        _json(output / "sources.json", {"sources": entries})
    original = yaml.safe_load((ROOT / "configs/demo_classes.yaml").read_text(encoding="utf-8"))
    config = {"path": str(output.resolve()), "train": "images/train", "val": "images/val", "test": "images/test",
              "nc": 20, "names": original["names"]}
    (output / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    qualities = [record["label_polygon_quality"]["iou"] for entry in entries
                 for record in json.loads((output / entry["meta"]).read_text(encoding="utf-8"))["instances"] if record["yolo_labelled"]]
    bands = {}
    for split in counts:
        count_bands = Counter()
        for entry in entries:
            if entry["split"] != split:
                continue
            value = min(entry["visible_fractions"], default=1.)
            band = ("negative" if not entry["visible_fractions"] else "low" if value >= .85 else
                    "moderate" if value >= .50 else "heavy" if value >= .15 else "extreme")
            count_bands[band] += 1
        bands[split] = dict(count_bands)
    summary = {"complete": True, "pilot": pilot, "counts": dict(Counter(entry["split"] for entry in entries)),
               "state_counts": dict(Counter(entry["state"] for entry in entries)), "hand_families": HAND_FAMILIES,
               "visibility_bands": bands, "polygon_iou_below_098": sum(value < .98 for value in qualities),
               "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "cad_sha256": {str(cls): hashlib.sha256((ROOT / renderer.catalog[cls]["mesh"]).read_bytes()).hexdigest() for cls in (4, 5)},
               "elapsed_s": time.perf_counter() - started, "seconds_per_scene": (time.perf_counter() - started) / max(1, len(entries)),
               "polygon_iou_min": min(qualities, default=None), "polygon_iou_mean": float(np.mean(qualities)) if qualities else None,
               "style": "procedural_stylized_not_photoreal", "test_policy": "independent_seeds_and_unseen_hand_pose_families"}
    _json(output / "dataset_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/pair05_occlusion_v1")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--train", type=int, default=320)
    parser.add_argument("--val", type=int, default=80)
    parser.add_argument("--test", type=int, default=80)
    parser.add_argument("--seconds-limit", type=float, default=300)
    args = parser.parse_args()
    output = Path(args.output)
    output = output if output.is_absolute() else ROOT / output
    if args.pilot:
        output = output / "pilot"
    generate(output, {"pilot": 12} if args.pilot else {"train": args.train, "val": args.val, "test": args.test},
             args.pilot, args.seconds_limit)


if __name__ == "__main__":
    main()
