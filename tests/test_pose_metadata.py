from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from generate_synthetic import pinhole_intrinsics, pose_record  # noqa: E402
from build_monocular_pose_dataset import pose_label  # noqa: E402
from monocular_geometry import (  # noqa: E402
    BOX_CORNER_NAMES,
    BOX_CORNER_OKS_SIGMAS,
    camera_matrix,
    load_pose_catalog,
    model_box_keypoints,
    project_points,
    solve_pnp_pose,
)
from validate_3d_assets import validate_catalog  # noqa: E402


class PoseMetadataTests(unittest.TestCase):
    def test_custom_box_corner_sigmas_match_keypoint_count(self) -> None:
        self.assertEqual(len(BOX_CORNER_OKS_SIGMAS), len(BOX_CORNER_NAMES))
        self.assertTrue(all(value > 0 for value in BOX_CORNER_OKS_SIGMAS))

    def test_pose_record_scales_translation_and_uses_opencv_camera_axes(self) -> None:
        stl_to_world = np.eye(4, dtype=np.float32)
        stl_to_world[:3, 3] = [1.0, 2.0, 3.0]
        record = pose_record(stl_to_world, np.eye(4, dtype=np.float32), 0.001)
        self.assertTrue(np.allclose(record["translation_m"], [0.001, -0.002, -0.003]))
        rotation = np.asarray(record["rotation_matrix"])
        self.assertTrue(np.allclose(rotation.T @ rotation, np.eye(3)))
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0)

    def test_pinhole_intrinsics_are_centered_and_positive(self) -> None:
        camera = pinhole_intrinsics(640, np.deg2rad(48.0))
        self.assertGreater(camera["fx"], 0)
        self.assertEqual(camera["fx"], camera["fy"])
        self.assertEqual(camera["cx"], 320.0)
        self.assertEqual(camera["cy"], 320.0)

    def test_pose_catalog_has_all_twenty_meshes(self) -> None:
        catalog, errors = validate_catalog(ROOT / "configs" / "pose_catalog.yaml")
        self.assertEqual(errors, [])
        self.assertEqual(set(catalog), set(range(20)))

    def test_pose_frame_schema_is_valid_json(self) -> None:
        schema = json.loads((ROOT / "schemas" / "pose_frame.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(schema["properties"]["schema_version"]["const"], "1.0")
        self.assertIn("assembly", schema["properties"])

    def test_exact_box_projections_recover_pose_with_pnp(self) -> None:
        model = load_pose_catalog()[0]
        object_points = model_box_keypoints(model)
        intrinsics = np.array([[700.0, 0.0, 320.0], [0.0, 700.0, 240.0], [0.0, 0.0, 1.0]])
        expected = np.eye(4)
        expected[:3, :3], _ = __import__("cv2").Rodrigues(np.array([0.2, -0.1, 0.3]))
        expected[:3, 3] = [0.01, -0.02, 0.40]
        pixels, _ = project_points(object_points, expected, intrinsics)
        actual, inliers, rmse = solve_pnp_pose(object_points, pixels, intrinsics, reprojection_error_px=1.0)
        self.assertEqual(len(inliers), 8)
        self.assertLess(rmse, 1e-4)
        self.assertTrue(np.allclose(actual, expected, atol=1e-5))

    def test_pose_label_has_yolo_box_and_eight_keypoints(self) -> None:
        model = load_pose_catalog()[0]
        transform = np.eye(4)
        transform[:3, 3] = [0.0, 0.0, 0.40]
        camera = {
            "width": 640,
            "height": 480,
            "fx": 700.0,
            "fy": 700.0,
            "cx": 320.0,
            "cy": 240.0,
        }
        metadata = {"camera": camera}
        instance = {
            "class_id": 0,
            "mask_id": 1,
            "pose": {"transform_model_m_to_camera_m": transform.tolist()},
        }
        mask = np.zeros((480, 640), dtype=np.uint16)
        mask[180:300, 250:390] = 1
        line = pose_label(metadata, instance, mask, {0: model})
        self.assertIsNotNone(line)
        self.assertEqual(len(line.split()), 5 + 8 * 3)


if __name__ == "__main__":
    unittest.main()
