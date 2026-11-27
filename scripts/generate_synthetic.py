"""Render reproducible single- and multi-brick RGB/mask scenes from corrected STL."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pyrender
import trimesh
import yaml
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
_MESH_CACHE: dict[int, trimesh.Trimesh] = {}


def camera_pose(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(forward, up))) > 0.97:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = np.column_stack((right, true_up, -forward))
    pose[:3, 3] = eye
    return pose


def wood_texture(rng: np.random.Generator, size: int = 512) -> Image.Image:
    base = rng.integers(95, 190, 3, dtype=np.uint8)
    coarse_y = np.linspace(0, size - 1, 18)
    coarse = rng.normal(0, 15, len(coarse_y))
    grain = np.interp(np.arange(size), coarse_y, coarse)
    fine = rng.normal(0, 2.2, (size, size, 1))
    pixels = np.clip(base[None, None, :] + grain[:, None, None] + fine, 0, 255).astype(np.uint8)
    img = Image.fromarray(pixels, "RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    for _ in range(14):
        y = int(rng.integers(0, size))
        draw.line((0, y, size, y + int(rng.integers(-20, 20))), fill=(65, 37, 18, 28), width=int(rng.integers(1, 5)))
    return img


def background_material(rng: np.random.Generator) -> tuple[pyrender.MetallicRoughnessMaterial, bool]:
    choice = int(rng.integers(0, 4))
    if choice == 0:
        color = np.array([rng.uniform(0.30, 0.60), rng.uniform(0.16, 0.38), rng.uniform(0.07, 0.20)])
        factor = np.r_[color, 1.0]
        wood = True
    else:
        shades = ([225, 225, 220], [70, 75, 82], [145, 165, 178])
        color = np.array(shades[choice - 1], dtype=np.float32) / 255.0
        factor = np.r_[color, 1.0]
        wood = False
    return pyrender.MetallicRoughnessMaterial(baseColorFactor=factor, metallicFactor=0.0, roughnessFactor=1.0), wood


def brick_material(rng: np.random.Generator) -> pyrender.MetallicRoughnessMaterial:
    # White dominates to match the physical bricks; a minority of colors is
    # sampled independently of class so color does not become a class label.
    if rng.random() < 0.78:
        v = float(rng.uniform(0.78, 1.0))
        color = (v, v, v, 1.0)
    else:
        color = tuple(float(x) for x in rng.uniform(0.25, 0.95, 3)) + (1.0,)
    return pyrender.MetallicRoughnessMaterial(baseColorFactor=color, metallicFactor=0.0, roughnessFactor=float(rng.uniform(0.35, 0.9)))


def load_classes() -> list[dict]:
    cfg = yaml.safe_load((ROOT / "configs/demo_classes.yaml").read_text(encoding="utf-8"))
    return cfg["classes"]


def make_scene(renderer: pyrender.OffscreenRenderer, classes: list[dict], primary_id: int,
               rng: np.random.Generator, size: int, multi: bool) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    chosen = [primary_id]
    if multi and rng.random() < 0.35:
        chosen.append(int(rng.integers(0, len(classes))))
    if multi and rng.random() < 0.08:
        chosen.append(int(rng.integers(0, len(classes))))

    scene = pyrender.Scene(bg_color=np.array([190, 190, 190, 255], dtype=np.uint8),
                           ambient_light=np.array([0.32, 0.32, 0.32]))
    ground_color = np.array([0.55, 0.55, 0.55, 1.0])
    ground = trimesh.creation.box(extents=(80, 80, 0.08))
    ground.apply_translation((0, 0, -0.04))
    bg_material, use_wood = background_material(rng)
    ground_mesh = pyrender.Mesh.from_trimesh(ground, material=bg_material, smooth=False)
    ground_node = scene.add(ground_mesh)

    nodes: list[tuple[object, int, int]] = []
    records: list[dict] = []
    for k, class_id in enumerate(chosen):
        item = classes[class_id]
        path = ROOT / "data/bricks_corrected" / f"{item['name']}.stl"
        if class_id not in _MESH_CACHE:
            _MESH_CACHE[class_id] = trimesh.load_mesh(path, process=True)
        mesh = _MESH_CACHE[class_id].copy()
        mesh.apply_translation(-mesh.bounding_box.centroid)
        rotation = trimesh.transformations.euler_matrix(
            float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(-math.pi, math.pi)),
            float(rng.uniform(-math.pi, math.pi)), axes="sxyz"
        )
        mesh.apply_transform(rotation)
        zmin = float(mesh.bounds[0, 2])
        x = float(rng.uniform(-1.2, 1.2)) if len(chosen) > 1 else 0.0
        y = float(rng.uniform(-0.8, 0.8)) if len(chosen) > 1 else 0.0
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = np.eye(3, dtype=np.float32)
        pose[:3, 3] = (x, y, -zmin + 0.001)
        node = scene.add(pyrender.Mesh.from_trimesh(mesh, material=brick_material(rng), smooth=True), pose=pose)
        mask_id = k + 1
        nodes.append((node, class_id, mask_id))
        records.append({"class_id": class_id, "name": item["name"], "instance": k, "mask_id": mask_id})

    radius = max(float(_MESH_CACHE[i].extents.max()) for i in chosen)
    radius = max(radius, 2.0)
    az = float(rng.uniform(-math.pi, math.pi))
    el = float(rng.uniform(math.radians(22), math.radians(78)))
    distance = radius * float(rng.uniform(2.7, 4.1))
    target = np.array([0.0, 0.0, radius * 0.20])
    eye = target + distance * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    pose = camera_pose(eye, target)
    scene.add(pyrender.PerspectiveCamera(yfov=math.radians(48), znear=0.05, zfar=150), pose=pose)
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=float(rng.uniform(2.2, 3.8)))
    light_pose = camera_pose(eye * 0.7, np.zeros(3))
    scene.add(light, pose=light_pose)
    color, _ = renderer.render(scene)
    color = color.copy()
    seg_map = {ground_node: np.array([0, 0, 0], dtype=np.uint8)}
    for node, _, code in nodes:
        seg_map[node] = np.array([code, 0, 0], dtype=np.uint8)
    seg, _ = renderer.render(scene, flags=pyrender.RenderFlags.SEG, seg_node_map=seg_map)
    masks = np.zeros((size, size), dtype=np.uint16)
    for node, class_id, code in nodes:
        masks[seg[:, :, 0] == code] = code
    if use_wood:
        texture = cv2.resize(np.asarray(wood_texture(rng)), (size, size), interpolation=cv2.INTER_LINEAR)
        color[masks == 0] = texture[masks == 0]
    # Mild sensor noise and blur only touch RGB, preserving exact masks.
    if rng.random() < 0.3:
        noise = rng.normal(0, rng.uniform(1.0, 5.0), color.shape).astype(np.int16)
        color = np.clip(color.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.12:
        color = cv2.GaussianBlur(color, (3, 3), float(rng.uniform(0.2, 0.8)))
    scene.clear()
    return color, masks, records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count-per-class", type=int, default=50)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--classes", default=None, help="comma-separated zero-based class IDs; default: all 20")
    ap.add_argument("--output", default="data/demo_v1/raw", help="output directory relative to project root")
    ap.add_argument("--previews-only", action="store_true")
    ap.add_argument("--multi", action="store_true")
    args = ap.parse_args()
    classes = load_classes()
    out = (ROOT / args.output).resolve()
    for name in ("images", "masks", "meta", "overlays"):
        (out / name).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    renderer = pyrender.OffscreenRenderer(viewport_width=args.size, viewport_height=args.size)
    try:
        class_ids = list(range(len(classes))) if args.classes is None else [int(x.strip()) for x in args.classes.split(",") if x.strip()]
        if not class_ids or any(i < 0 or i >= len(classes) for i in class_ids):
            raise ValueError(f"Invalid class IDs: {class_ids}")
        samples = [(i, 0, 0) for i in class_ids] if args.previews_only else [
            (i, j, int(rng.integers(10000000))) for i in class_ids for j in range(args.count_per_class)
        ]
        for index, (class_id, sample_id, sample_seed) in enumerate(samples):
            local_seed = args.seed + sample_seed + class_id * 100003 + sample_id
            local_rng = np.random.default_rng(local_seed)
            rgb, mask, records = make_scene(renderer, classes, class_id, local_rng, args.size, args.multi and not args.previews_only)
            stem = f"{classes[class_id]['name']}_{sample_id:04d}"
            cv2.imwrite(str(out / "images" / f"{stem}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(out / "masks" / f"{stem}.png"), mask)
            (out / "meta" / f"{stem}.json").write_text(json.dumps({"seed": int(local_seed), "primary_class": class_id, "instances": records}, ensure_ascii=False, indent=2), encoding="utf-8")
            overlay = rgb.copy()
            for record in records:
                m = mask == record["mask_id"]
                tint = np.array([255, 80 + (record["mask_id"] * 70) % 170, 40], dtype=np.uint8)
                overlay[m] = (0.55 * overlay[m] + 0.45 * tint).astype(np.uint8)
            cv2.imwrite(str(out / "overlays" / f"{stem}.jpg"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            if (index + 1) % 20 == 0 or index + 1 == len(samples):
                print(f"rendered {index + 1}/{len(samples)}")
    finally:
        renderer.delete()


if __name__ == "__main__":
    main()
