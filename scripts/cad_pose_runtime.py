"""Local segmentation -> isolated crop rotation -> metric mask/CAD translation.

Inputs are undistorted BGR frames and their matching OpenCV camera matrix. Poses
map CAD coordinates in metres to camera coordinates (x right, y down, z forward).
The bbox fit score checks consistency, not rotation accuracy or pose confidence.
"""
from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from build_rotation_crop_dataset import square_instance_crop
from monocular_geometry import ROOT, load_pose_catalog
from silhouette_geometry import estimate_translation_from_mask, load_metric_mesh
from train_rotation_regressor import ClassConditionedRotationRegressor, resolve_device, rotation_6d_to_matrix


def _local_file(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Required local file is missing: {path}")
    return path.resolve()


def _box_points(vertices: np.ndarray) -> np.ndarray:
    xmin, ymin, zmin = vertices.min(axis=0)
    xmax, ymax, zmax = vertices.max(axis=0)
    return np.array([
        [xmin, ymin, zmin], [xmax, ymin, zmin], [xmax, ymax, zmin], [xmin, ymax, zmin],
        [xmin, ymin, zmax], [xmax, ymin, zmax], [xmax, ymax, zmax], [xmin, ymax, zmax],
    ], dtype=np.float64)


class CadPoseRuntime:
    """Load both local checkpoints once; keep all twenty metric CAD meshes cached.

    ``roi`` is an optional full-frame xyxy rectangle. Detections outside it are
    filtered, while in-region detections with failed poses remain in the result
    with ``pose=None`` and an explicit ``reason``. No ground-truth mask/class or
    pose is accepted. A successful solve is an estimate, not a calibrated score.
    """

    def __init__(self, segmentation_weights: str | Path, rotation_checkpoint: str | Path,
                 device: str = "0", catalog_path: str | Path | None = None,
                 max_fit_error: float = 0.35) -> None:
        # Check files before creating YOLO, whose string aliases can download weights.
        segmentation_path = _local_file(segmentation_weights)
        rotation_path = _local_file(rotation_checkpoint)
        self.device = resolve_device(str(device))
        if not np.isfinite(max_fit_error) or max_fit_error <= 0:
            raise ValueError("max_fit_error must be finite and positive")
        self.max_fit_error = float(max_fit_error)
        checkpoint = torch.load(rotation_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or not {"model", "classes", "crop_size"} <= checkpoint.keys():
            raise ValueError("Rotation checkpoint must contain model, classes, and crop_size")
        self.classes = int(checkpoint["classes"])
        self.crop_size = int(checkpoint["crop_size"])
        if self.classes < 1 or not 64 <= self.crop_size <= 1024:
            raise ValueError("Rotation checkpoint has invalid class count or crop size")
        self.catalog = load_pose_catalog(_local_file(catalog_path) if catalog_path else None)
        if set(self.catalog) != set(range(self.classes)):
            raise ValueError("CAD catalog class IDs do not match the rotation checkpoint")
        self.rotation_model = ClassConditionedRotationRegressor(self.classes, pretrained=False)
        self.rotation_model.load_state_dict(checkpoint["model"], strict=True)
        self.rotation_model.to(self.device).eval()
        self.meshes = {class_id: load_metric_mesh(item) for class_id, item in self.catalog.items()}
        for class_id, (vertices, faces) in self.meshes.items():
            if not len(vertices) or not len(faces) or not np.all(np.isfinite(vertices)):
                raise ValueError(f"Invalid metric CAD mesh for class {class_id}")
        self.box_points = {class_id: _box_points(mesh[0]) for class_id, mesh in self.meshes.items()}
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".codex" / "ultralytics"))
        from ultralytics import YOLO

        self.segmenter = YOLO(str(segmentation_path), task="segment")
        if self.segmenter.task != "segment":
            raise ValueError("Segmentation checkpoint must contain an instance segmentation model")
        names = self.segmenter.names
        if set(int(key) for key in names) != set(self.catalog):
            raise ValueError("Segmentation classes do not match the CAD/rotation class IDs")
        for class_id, item in self.catalog.items():
            if names[class_id] != item["name"]:
                raise ValueError(f"Segmentation/CAD class name mismatch for class {class_id}")
        self.checkpoint_info = {
            "rotation_checkpoint": str(rotation_path), "segmentation_weights": str(segmentation_path),
            "classes": self.classes, "crop_size": self.crop_size, "epoch": checkpoint.get("epoch"),
            "symmetry_status": checkpoint.get("symmetry_status"),
            "coordinate_convention": "model_m_to_camera_m_opencv", "crop_padding": 1.30,
        }

    def _infer_rotations(self, crops: list[np.ndarray], class_ids: list[int]) -> np.ndarray:
        # Training reads the saved BGR crop through PIL RGB, then ToTensor/Normalize.
        images = np.stack([cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) for crop in crops])
        batch = torch.from_numpy(images).permute(0, 3, 1, 2).to(self.device, dtype=torch.float32) / 255.0
        mean = batch.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = batch.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        ids = torch.tensor(class_ids, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            values = self.rotation_model((batch - mean) / std, ids)
            rotations = rotation_6d_to_matrix(values)
        return rotations.cpu().numpy().astype(np.float64)

    def predict(self, frame_bgr: np.ndarray, intrinsics: np.ndarray, conf: float = 0.35,
                roi: tuple[float, float, float, float] | None = None,
                max_instances: int = 8, allowed_classes: tuple[int, ...] | None = None) -> tuple[list[dict], dict]:
        """Return observation dictionaries and counters; image coordinates stay full-frame.

        Observation keys: box (xyxy), class_id, confidence, mask (HxW bool), pose
        (4x4 or None), fit_error (normalized bbox RMSE or None), and reason.
        """
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
            raise ValueError("frame_bgr must be an HxWx3 uint8 BGR image")
        height, width = frame_bgr.shape[:2]
        if not height or not width:
            raise ValueError("frame_bgr must not be empty")
        intrinsics = np.asarray(intrinsics, dtype=np.float64)
        if (intrinsics.shape != (3, 3) or not np.all(np.isfinite(intrinsics))
                or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0
                or not np.allclose(intrinsics[2], [0, 0, 1])):
            raise ValueError("intrinsics must be a finite OpenCV 3x3 camera matrix with positive focal lengths")
        if not 0 < conf <= 1 or max_instances < 1:
            raise ValueError("conf must be in (0, 1] and max_instances must be positive")
        allowed = None if allowed_classes is None else set(allowed_classes)
        if allowed is not None and (not allowed or not allowed <= set(self.meshes)):
            raise ValueError("allowed_classes must contain valid CAD class IDs")
        region = np.array([0, 0, width, height] if roi is None else roi, dtype=np.float64)
        if region.shape != (4,) or not np.all(np.isfinite(region)):
            raise ValueError("roi must be a finite xyxy rectangle")
        region = np.clip(region, [0, 0, 0, 0], [width, height, width, height])
        if np.any(region[2:] <= region[:2]):
            raise ValueError("roi must intersect the image with positive width and height")
        region_area = float(np.prod(region[2:] - region[:2]))
        start = perf_counter()
        # Retina masks are in original image coordinates, avoiding letterbox stretching.
        prediction_options = {} if allowed is None else {"classes": sorted(allowed)}
        result = self.segmenter.predict(source=frame_bgr, conf=conf, device=str(self.device),
                                        retina_masks=True, verbose=False, max_det=100, **prediction_options)[0]
        boxes = result.boxes
        stats = {"raw_detections": len(boxes) if boxes is not None else 0,
                 "region_detections": 0, "region_rejected": 0, "limit_rejected": 0,
                 "solved_poses": 0, "rejected_poses": 0, "class_rejected": 0}
        observations: list[dict] = []
        crops, pending = [], []
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confidences = boxes.conf.detach().cpu().numpy()
            class_ids = boxes.cls.detach().cpu().numpy()
            masks = result.masks.data.detach().cpu().numpy() if result.masks is not None else None
            for index in np.argsort(-confidences):
                class_id = int(class_ids[index]) if np.isfinite(class_ids[index]) else -1
                if allowed is not None and class_id not in allowed:
                    stats["class_rejected"] += 1
                    continue
                box = np.asarray(xyxy[index], dtype=np.float64)
                if not np.all(np.isfinite(box)) or np.any(box[2:] <= box[:2]):
                    stats["region_rejected"] += 1
                    continue
                area = float(np.prod(box[2:] - box[:2]))
                overlap = float(np.prod(np.maximum(0, np.minimum(box[2:], region[2:])
                                                  - np.maximum(box[:2], region[:2]))))
                if overlap / area < 0.90 or area > region_area * 0.80:
                    stats["region_rejected"] += 1
                    continue
                stats["region_detections"] += 1
                if len(observations) >= max_instances:
                    stats["limit_rejected"] += 1
                    continue
                observation = {"box": box, "class_id": class_id, "confidence": float(confidences[index]),
                               "mask": np.zeros((height, width), dtype=bool), "pose": None,
                               "fit_error": None, "reason": "pending"}
                observations.append(observation)
                if class_id not in self.meshes:
                    observation["reason"] = "unsupported_class"
                    continue
                if masks is None or index >= len(masks):
                    observation["reason"] = "missing_instance_mask"
                    continue
                if masks[index].shape != (height, width) or not np.all(np.isfinite(masks[index])):
                    observation["reason"] = "invalid_mask_coordinates"
                    continue
                mask = masks[index] > 0.5
                observation["mask"] = mask
                if np.min(box[2:] - box[:2]) < 8 or np.count_nonzero(mask) < 80:
                    observation["reason"] = "instance_too_small"
                    continue
                try:
                    crop = square_instance_crop(frame_bgr, mask, self.crop_size, 1.30)
                    if crop is None:
                        observation["reason"] = "empty_crop"
                        continue
                    crops.append(crop)
                    pending.append(observation)
                except (ValueError, IndexError, cv2.error) as error:
                    observation["reason"] = f"crop_failed: {type(error).__name__}"
        if pending:
            try:
                rotations = self._infer_rotations(crops, [item["class_id"] for item in pending])
                if rotations.shape != (len(pending), 3, 3):
                    raise ValueError("Rotation model returned an incompatible batch shape")
            except Exception as error:
                for item in pending:
                    item["reason"] = f"rotation_inference_failed: {type(error).__name__}: {error}"
            else:
                for item, rotation in zip(pending, rotations):
                    self._solve_pose(item, rotation, intrinsics)
        stats["solved_poses"] = sum(item["pose"] is not None for item in observations)
        stats["rejected_poses"] = len(observations) - stats["solved_poses"]
        stats["inference_ms"] = (perf_counter() - start) * 1000.0
        return observations, stats

    def _solve_pose(self, item: dict, rotation: np.ndarray, intrinsics: np.ndarray) -> None:
        if (not np.all(np.isfinite(rotation))
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
                or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3)):
            item["reason"] = "invalid_rotation"
            return
        try:
            vertices = self.meshes[item["class_id"]][0]
            translation, fit_error = estimate_translation_from_mask(vertices, rotation, intrinsics, item["mask"])
            translation = np.asarray(translation, dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(translation)) or not np.isfinite(fit_error):
                item["reason"] = "nonfinite_translation"
                return
            item["fit_error"] = float(fit_error)
            camera_depths = (rotation @ vertices.T)[2] + translation[2]
            if translation[2] <= 0 or np.any(camera_depths <= 1e-5):
                item["reason"] = "nonpositive_depth"
                return
            if fit_error > self.max_fit_error:
                item["reason"] = "inconsistent_mask_cad_fit"
                return
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3] = rotation
            pose[:3, 3] = translation
            item["pose"] = pose
            item["reason"] = "ok"
        except Exception as error:
            item["reason"] = f"translation_failed: {type(error).__name__}: {error}"
