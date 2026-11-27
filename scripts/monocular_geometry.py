"""Geometry helpers for monocular CAD keypoints and PnP pose recovery."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import trimesh
import yaml


ROOT = Path(__file__).resolve().parents[1]
BOX_CORNER_NAMES = (
    "xmin_ymin_zmin",
    "xmax_ymin_zmin",
    "xmax_ymax_zmin",
    "xmin_ymax_zmin",
    "xmin_ymin_zmax",
    "xmax_ymin_zmax",
    "xmax_ymax_zmax",
    "xmin_ymax_zmax",
)
# Wider than human-joint OKS sigmas so small-object virtual-corner loss does not
# saturate before the randomly initialized pose head reaches the object.
BOX_CORNER_OKS_SIGMAS = (0.5,) * len(BOX_CORNER_NAMES)


def load_pose_catalog(path: Path | None = None) -> dict[int, dict]:
    path = path or ROOT / "configs" / "pose_catalog.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {int(item["class_id"]): item for item in config["models"]}


def model_box_keypoints(model: dict) -> np.ndarray:
    """Return the eight model-axis bounding-box corners in metres."""
    mesh_path = Path(model["mesh"])
    if not mesh_path.is_absolute():
        mesh_path = ROOT / mesh_path
    mesh = trimesh.load_mesh(mesh_path, process=False)
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    xmin, ymin, zmin = bounds[0]
    xmax, ymax, zmax = bounds[1]
    points = np.array(
        [
            [xmin, ymin, zmin],
            [xmax, ymin, zmin],
            [xmax, ymax, zmin],
            [xmin, ymax, zmin],
            [xmin, ymin, zmax],
            [xmax, ymin, zmax],
            [xmax, ymax, zmax],
            [xmin, ymax, zmax],
        ],
        dtype=np.float64,
    )
    return points * float(model["mesh_unit_to_meter"])


def camera_matrix(camera: dict) -> np.ndarray:
    return np.array(
        [
            [float(camera["fx"]), 0.0, float(camera["cx"])],
            [0.0, float(camera["fy"]), float(camera["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def project_points(points_model_m: np.ndarray, model_to_camera_m: np.ndarray,
                   intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points_model_m, dtype=np.float64)
    transform = np.asarray(model_to_camera_m, dtype=np.float64)
    camera_points = (transform[:3, :3] @ points.T).T + transform[:3, 3]
    depth = camera_points[:, 2]
    pixels_h = (intrinsics @ camera_points.T).T
    pixels = np.full((len(points), 2), np.nan, dtype=np.float64)
    valid = depth > 1e-8
    pixels[valid] = pixels_h[valid, :2] / pixels_h[valid, 2:3]
    return pixels, depth


def solve_pnp_pose(points_model_m: np.ndarray, points_image_px: np.ndarray,
                   intrinsics: np.ndarray, distortion: np.ndarray | None = None,
                   reprojection_error_px: float = 6.0,
                   flags: int = cv2.SOLVEPNP_EPNP) -> tuple[np.ndarray, np.ndarray, float]:
    """Recover model-to-camera pose and return transform, inlier indices and RMSE."""
    object_points = np.asarray(points_model_m, dtype=np.float64).reshape(-1, 3)
    image_points = np.asarray(points_image_px, dtype=np.float64).reshape(-1, 2)
    if len(object_points) < 4 or len(object_points) != len(image_points):
        raise ValueError("PnP requires at least four matching 3D and 2D points")
    distortion = np.zeros(5, dtype=np.float64) if distortion is None else np.asarray(distortion, dtype=np.float64)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        object_points,
        image_points,
        np.asarray(intrinsics, dtype=np.float64),
        distortion,
        iterationsCount=200,
        reprojectionError=float(reprojection_error_px),
        confidence=0.999,
        flags=flags,
    )
    if not ok or inliers is None or len(inliers) < 4:
        raise ValueError("solvePnPRansac could not find a valid pose")
    inlier_ids = inliers.reshape(-1)
    rvec, tvec = cv2.solvePnPRefineLM(
        object_points[inlier_ids],
        image_points[inlier_ids],
        np.asarray(intrinsics, dtype=np.float64),
        distortion,
        rvec,
        tvec,
    )
    rotation, _ = cv2.Rodrigues(rvec)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = tvec.reshape(3)
    projected, _ = cv2.projectPoints(
        object_points[inlier_ids], rvec, tvec,
        np.asarray(intrinsics, dtype=np.float64), distortion
    )
    residual = projected.reshape(-1, 2) - image_points[inlier_ids]
    rmse = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
    return transform, inlier_ids, rmse
