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
from symmetry_geometry import (  # noqa: E402
    axis_rotation_subgroups,
    corner_permutation,
    largest_contained_rotation_subgroup,
    proper_axis_rotations,
)
from silhouette_geometry import (  # noqa: E402
    estimate_translation_from_mask,
    mask_iou,
    mask_overlap_metrics,
    render_mesh_silhouette,
)
from build_rotation_crop_dataset import square_instance_crop  # noqa: E402
from train_rotation_regressor import ClassConditionedRotationRegressor, rotation_6d_to_matrix  # noqa: E402


class PoseMetadataTests(unittest.TestCase):
    def test_mask_box_recovers_translation_when_rotation_is_known(self) -> None:
        vertices = np.array(
            [[x, y, z] for x in (-0.02, 0.02) for y in (-0.01, 0.01) for z in (-0.005, 0.005)],
            dtype=np.float64,
        )
        faces = __import__("scipy").spatial.ConvexHull(vertices).simplices
        intrinsics = np.array([[600.0, 0.0, 160.0], [0.0, 600.0, 120.0], [0.0, 0.0, 1.0]])
        transform = np.eye(4)
        transform[:3, 3] = [0.015, -0.008, 0.35]
        mask = render_mesh_silhouette(vertices, faces, transform, intrinsics, 240, 320)
        estimated, _ = estimate_translation_from_mask(vertices, transform[:3, :3], intrinsics, mask)
        self.assertTrue(np.allclose(estimated, transform[:3, 3], atol=0.006))

    def test_square_instance_crop_is_centered_and_sized(self) -> None:
        image = np.zeros((20, 30, 3), dtype=np.uint8)
        image[5:15, 10:14] = 255
        mask = np.zeros((20, 30), dtype=bool)
        mask[5:15, 10:14] = True
        crop = square_instance_crop(image, mask, 64, 1.2)
        self.assertEqual(crop.shape, (64, 64, 3))
        self.assertGreater(int(crop.max()), 0)

    def test_rotation_6d_conversion_produces_proper_rotation(self) -> None:
        values = __import__("torch").tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
        rotation = rotation_6d_to_matrix(values)[0].numpy()
        self.assertTrue(np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6))
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=6)

    def test_shared_rotation_regressor_outputs_one_rotation_per_crop(self) -> None:
        torch = __import__("torch")
        model = ClassConditionedRotationRegressor(classes=20, pretrained=False)
        with torch.no_grad():
            output = model(torch.zeros((2, 3, 224, 224)), torch.tensor([0, 19]))
        self.assertEqual(tuple(output.shape), (2, 6))

    def test_mask_iou_handles_identical_disjoint_and_empty_masks(self) -> None:
        left = np.zeros((8, 8), dtype=np.uint8)
        right = np.zeros((8, 8), dtype=np.uint8)
        self.assertEqual(mask_iou(left, right), 1.0)
        left[1:3, 1:3] = 1
        right[1:3, 1:3] = 1
        self.assertEqual(mask_iou(left, right), 1.0)
        right[:] = 0
        right[5:7, 5:7] = 1
        self.assertEqual(mask_iou(left, right), 0.0)

    def test_mask_overlap_metrics_separate_occlusion_from_alignment(self) -> None:
        rendered = np.ones((4, 4), dtype=np.uint8)
        truth = np.zeros((4, 4), dtype=np.uint8)
        truth[:2] = 1
        metrics = mask_overlap_metrics(truth, rendered)
        self.assertEqual(metrics["visible_truth_recall"], 1.0)
        self.assertEqual(metrics["rendered_precision"], 0.5)
        self.assertEqual(metrics["iou"], 0.5)

    def test_cube_rotation_group_has_24_unique_proper_rotations(self) -> None:
        rotations = proper_axis_rotations()
        self.assertEqual(len(rotations), 24)
        self.assertEqual(len({tuple(rotation.flatten()) for rotation in rotations}), 24)
        for rotation in rotations:
            self.assertTrue(np.allclose(rotation.T @ rotation, np.eye(3)))
            self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0)

    def test_axis_rotations_produce_box_corner_permutations(self) -> None:
        permutations = [corner_permutation(rotation) for rotation in proper_axis_rotations()]
        self.assertEqual(len(set(permutations)), 24)
        self.assertTrue(all(sorted(permutation) == list(range(8)) for permutation in permutations))

    def test_enumerated_axis_rotation_subgroups_are_closed(self) -> None:
        rotations = proper_axis_rotations()
        lookup = {tuple(rotation.flatten()): index for index, rotation in enumerate(rotations)}
        subgroups = axis_rotation_subgroups()
        self.assertGreater(len(subgroups), 1)
        for subgroup in subgroups:
            self.assertIn(0, subgroup)
            for left in subgroup:
                for right in subgroup:
                    product = tuple(np.rint(rotations[left] @ rotations[right]).flatten())
                    self.assertIn(lookup[product], subgroup)

    def test_raw_symmetry_candidates_are_reduced_to_a_valid_subgroup(self) -> None:
        selected = largest_contained_rotation_subgroup(set(range(20)))
        self.assertTrue(selected.issubset(set(range(20))))
        self.assertNotEqual(len(selected), 20)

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
