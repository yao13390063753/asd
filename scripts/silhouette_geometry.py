"""Lightweight CPU silhouette rendering for metric CAD pose refinement."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.optimize import least_squares

from monocular_geometry import ROOT


def load_metric_mesh(model: dict) -> tuple[np.ndarray, np.ndarray]:
    path = Path(model["mesh"])
    if not path.is_absolute():
        path = ROOT / path
    mesh = trimesh.load_mesh(path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    vertices = np.asarray(mesh.vertices, dtype=np.float64) * float(model["mesh_unit_to_meter"])
    faces = np.asarray(mesh.faces, dtype=np.int32)
    return vertices, faces


def render_mesh_silhouette(vertices_model_m: np.ndarray, faces: np.ndarray,
                           model_to_camera_m: np.ndarray, intrinsics: np.ndarray,
                           height: int, width: int, near_m: float = 1e-5) -> np.ndarray:
    """Rasterize the union of projected mesh triangles into a binary mask."""
    vertices = np.asarray(vertices_model_m, dtype=np.float64)
    transform = np.asarray(model_to_camera_m, dtype=np.float64)
    camera_vertices = (transform[:3, :3] @ vertices.T).T + transform[:3, 3]
    depth = camera_vertices[:, 2]
    projected_h = (np.asarray(intrinsics, dtype=np.float64) @ camera_vertices.T).T
    projected = np.zeros((len(vertices), 2), dtype=np.float64)
    valid_vertices = depth > near_m
    projected[valid_vertices] = projected_h[valid_vertices, :2] / projected_h[valid_vertices, 2:3]
    valid_faces = np.all(valid_vertices[faces], axis=1)
    triangles = projected[faces[valid_faces]]
    finite = np.all(np.isfinite(triangles), axis=(1, 2))
    triangles = triangles[finite]
    mask = np.zeros((height, width), dtype=np.uint8)
    if not len(triangles):
        return mask
    # Coordinates well outside the image can overflow int32 after a failed pose.
    limit = float(max(height, width) * 16)
    triangles = np.clip(triangles, -limit, limit)
    polygons = np.rint(triangles).astype(np.int32)
    cv2.fillPoly(mask, polygons, 1, lineType=cv2.LINE_8)
    return mask


def mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    left_bool = np.asarray(left, dtype=bool)
    right_bool = np.asarray(right, dtype=bool)
    union = int(np.count_nonzero(left_bool | right_bool))
    if not union:
        return 1.0
    intersection = int(np.count_nonzero(left_bool & right_bool))
    return intersection / union


def mask_overlap_metrics(truth: np.ndarray, rendered: np.ndarray) -> dict[str, float]:
    """Return IoU plus visible-mask recall and rendered-mask precision."""
    truth_bool = np.asarray(truth, dtype=bool)
    rendered_bool = np.asarray(rendered, dtype=bool)
    intersection = int(np.count_nonzero(truth_bool & rendered_bool))
    truth_area = int(np.count_nonzero(truth_bool))
    rendered_area = int(np.count_nonzero(rendered_bool))
    union = truth_area + rendered_area - intersection
    return {
        "iou": intersection / union if union else 1.0,
        "visible_truth_recall": intersection / truth_area if truth_area else 1.0,
        "rendered_precision": intersection / rendered_area if rendered_area else 1.0,
    }


def mask_bbox_pixels(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float64)


def projected_vertex_bbox(vertices_model_m: np.ndarray, rotation: np.ndarray,
                          translation_m: np.ndarray, intrinsics: np.ndarray) -> np.ndarray | None:
    camera_points = (np.asarray(rotation, dtype=np.float64) @ np.asarray(vertices_model_m).T).T
    camera_points += np.asarray(translation_m, dtype=np.float64).reshape(3)
    valid = camera_points[:, 2] > 1e-6
    if not np.any(valid):
        return None
    projected_h = (np.asarray(intrinsics, dtype=np.float64) @ camera_points[valid].T).T
    pixels = projected_h[:, :2] / projected_h[:, 2:3]
    return np.array([pixels[:, 0].min(), pixels[:, 1].min(), pixels[:, 0].max(), pixels[:, 1].max()])


def estimate_translation_from_mask(vertices_model_m: np.ndarray, rotation: np.ndarray,
                                   intrinsics: np.ndarray, observed_mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Estimate metric translation from known rotation, CAD scale, and a 2D mask box."""
    observed = mask_bbox_pixels(observed_mask)
    if observed is None:
        raise ValueError("Observed mask is empty")
    rotated = (np.asarray(rotation, dtype=np.float64) @ np.asarray(vertices_model_m).T).T
    width_px = max(1.0, observed[2] - observed[0])
    height_px = max(1.0, observed[3] - observed[1])
    span_x = max(1e-6, float(np.ptp(rotated[:, 0])))
    span_y = max(1e-6, float(np.ptp(rotated[:, 1])))
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    z0 = float(np.median([fx * span_x / width_px, fy * span_y / height_px]))
    z0 = max(z0, float(np.ptp(rotated[:, 2])) + 1e-3)
    observed_center = (observed[:2] + observed[2:]) / 2.0
    rotated_center = (rotated.min(axis=0) + rotated.max(axis=0)) / 2.0
    x0 = (observed_center[0] - cx) * z0 / fx - rotated_center[0]
    y0 = (observed_center[1] - cy) * z0 / fy - rotated_center[1]
    scale = np.array([width_px, height_px, width_px, height_px], dtype=np.float64)

    def residual(translation: np.ndarray) -> np.ndarray:
        predicted = projected_vertex_bbox(vertices_model_m, rotation, translation, intrinsics)
        if predicted is None:
            return np.full(4, 100.0)
        return (predicted - observed) / scale

    minimum_z = max(float(np.max(-rotated[:, 2])) + 1e-4, 1e-3)
    maximum_z = max(0.5, z0 * 5.0)
    result = least_squares(
        residual,
        x0=np.array([x0, y0, z0], dtype=np.float64),
        bounds=(np.array([-0.5, -0.5, minimum_z]), np.array([0.5, 0.5, maximum_z])),
        max_nfev=100,
        xtol=1e-9,
        ftol=1e-9,
        gtol=1e-9,
    )
    rmse = float(np.sqrt(np.mean(residual(result.x) ** 2)))
    return result.x, rmse

