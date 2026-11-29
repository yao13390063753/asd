"""Runtime boundary checks with deterministic masks; no model downloads required."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from cad_pose_runtime import CadPoseRuntime  # noqa: E402
from silhouette_geometry import render_mesh_silhouette  # noqa: E402


class CadPoseRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runtime = CadPoseRuntime.__new__(CadPoseRuntime)
        self.runtime.device = torch.device("cpu")
        self.runtime.crop_size = 224
        self.runtime.max_fit_error = 0.35
        self.vertices = np.array([[x, y, z] for x in (-0.02, 0.02)
                                  for y in (-0.01, 0.01) for z in (-0.005, 0.005)])
        self.faces = __import__("scipy").spatial.ConvexHull(self.vertices).simplices
        self.runtime.meshes = {0: (self.vertices, self.faces), 1: (self.vertices, self.faces)}
        self.intrinsics = np.array([[600., 0, 160.], [0, 600., 120.], [0, 0, 1.]])
        self.frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.frame[:] = [20, 40, 220]
        self.truth = np.eye(4)
        self.truth[:3, 3] = [0.015, -0.008, 0.35]
        self.mask = render_mesh_silhouette(self.vertices, self.faces, self.truth,
                                           self.intrinsics, 240, 320).astype(bool)
        self.runtime._infer_rotations = Mock(side_effect=lambda crops, ids: np.repeat(
            np.eye(3)[None], len(ids), axis=0))

    def detections(self, masks: list[np.ndarray] | None = None,
                   classes: list[int] | None = None) -> None:
        actual_masks = [self.mask] if masks is None else masks
        boxes = []
        for mask in actual_masks:
            ys, xs = np.nonzero(mask)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])

        class Boxes:
            xyxy = torch.tensor(boxes, dtype=torch.float32)
            conf = torch.linspace(.95, .85, len(boxes))
            cls = torch.tensor(classes if classes is not None else [0] * len(boxes))

            def __len__(self) -> int:
                return len(self.xyxy)

        self.result = SimpleNamespace(boxes=Boxes(), masks=SimpleNamespace(
            data=torch.from_numpy(np.stack(actual_masks))))
        self.runtime.segmenter = SimpleNamespace(predict=Mock(return_value=[self.result]))

    def test_predicted_mask_recovers_metric_translation_without_oracle_pose(self) -> None:
        self.detections()
        observations, stats = self.runtime.predict(self.frame, self.intrinsics)
        self.assertEqual(stats["solved_poses"], 1)
        self.assertTrue(np.allclose(observations[0]["pose"][:3, 3], self.truth[:3, 3], atol=.006))
        self.assertLess(observations[0]["fit_error"], .05)
        self.assertEqual(observations[0]["mask"].shape, self.frame.shape[:2])
        self.assertTrue(self.runtime.segmenter.predict.call_args.kwargs["retina_masks"])

    def test_roi_rejects_outside_detection_before_rotation(self) -> None:
        self.detections()
        observations, stats = self.runtime.predict(self.frame, self.intrinsics, roi=(0, 0, 90, 90))
        self.assertEqual(observations, [])
        self.assertEqual(stats["region_rejected"], 1)
        self.runtime._infer_rotations.assert_not_called()

    def test_batches_rotations_with_predicted_class_ids(self) -> None:
        shifted = np.roll(self.mask, -90, axis=1)
        self.detections([self.mask, shifted], [1, 0])
        observations, stats = self.runtime.predict(self.frame, self.intrinsics)
        self.assertEqual(stats["solved_poses"], 2)
        self.runtime._infer_rotations.assert_called_once()
        crops, ids = self.runtime._infer_rotations.call_args.args
        self.assertEqual(ids, [1, 0])
        self.assertEqual(crops[0].shape, (224, 224, 3))
        self.assertEqual([item["class_id"] for item in observations], ids)

    def test_instance_limit_bounds_rotation_batch(self) -> None:
        self.detections([self.mask, np.roll(self.mask, -90, axis=1)])
        observations, stats = self.runtime.predict(self.frame, self.intrinsics, max_instances=1)
        self.assertEqual(len(observations), 1)
        self.assertEqual(stats["region_detections"], 2)
        self.assertEqual(stats["limit_rejected"], 1)
        self.assertEqual(len(self.runtime._infer_rotations.call_args.args[0]), 1)

    def test_class_filter_precedes_limit_and_rotation_without_relabelling(self) -> None:
        self.detections([self.mask, np.roll(self.mask, -90, axis=1)], [0, 1])
        observations, stats = self.runtime.predict(self.frame, self.intrinsics,
                                                   allowed_classes=(1,), max_instances=1)
        self.assertEqual([item["class_id"] for item in observations], [1])
        self.assertEqual(stats["class_rejected"], 1)
        self.assertEqual(self.runtime._infer_rotations.call_args.args[1], [1])
        self.assertEqual(self.runtime.segmenter.predict.call_args.kwargs["classes"], [1])

    def test_invalid_class_filter_fails_before_inference(self) -> None:
        self.detections()
        for allowed in ((), (99,)):
            with self.assertRaises(ValueError):
                self.runtime.predict(self.frame, self.intrinsics, allowed_classes=allowed)
        self.runtime.segmenter.predict.assert_not_called()

    def test_missing_mask_is_rejected_without_fake_pose(self) -> None:
        self.detections()
        self.result.masks = None
        observations, stats = self.runtime.predict(self.frame, self.intrinsics)
        self.assertIsNone(observations[0]["pose"])
        self.assertEqual(observations[0]["reason"], "missing_instance_mask")
        self.assertEqual(stats["rejected_poses"], 1)
        self.runtime._infer_rotations.assert_not_called()

    def test_mask_is_never_stretched_from_incorrect_coordinates(self) -> None:
        self.detections()
        self.result.masks.data = torch.ones((1, 120, 160))
        observations, _ = self.runtime.predict(self.frame, self.intrinsics)
        self.assertEqual(observations[0]["reason"], "invalid_mask_coordinates")
        self.assertIsNone(observations[0]["pose"])

    def test_bad_rotation_does_not_discard_other_instance(self) -> None:
        self.detections([self.mask, np.roll(self.mask, -90, axis=1)])
        self.runtime._infer_rotations.side_effect = None
        self.runtime._infer_rotations.return_value = np.stack([np.full((3, 3), np.nan), np.eye(3)])
        observations, stats = self.runtime.predict(self.frame, self.intrinsics)
        self.assertEqual(observations[0]["reason"], "invalid_rotation")
        self.assertIsNone(observations[0]["pose"])
        self.assertIsNotNone(observations[1]["pose"])
        self.assertEqual(stats["solved_poses"], 1)

    def test_translation_failures_and_bad_depth_are_explicit(self) -> None:
        self.detections()
        cases = [
            (ValueError("infeasible"), "translation_failed"),
            ((np.array([0, 0, -.1]), .01), "nonpositive_depth"),
            ((np.array([0, 0, np.nan]), .01), "nonfinite_translation"),
            ((np.array([0, 0, .3]), .9), "inconsistent_mask_cad_fit"),
        ]
        for value, reason in cases:
            with self.subTest(reason=reason), patch("cad_pose_runtime.estimate_translation_from_mask") as estimator:
                if isinstance(value, Exception):
                    estimator.side_effect = value
                else:
                    estimator.return_value = value
                observations, stats = self.runtime.predict(self.frame, self.intrinsics)
                self.assertIsNone(observations[0]["pose"])
                self.assertTrue(observations[0]["reason"].startswith(reason))
                self.assertEqual(stats["solved_poses"], 0)

    def test_zero_rotation_is_not_a_valid_rotation(self) -> None:
        self.detections()
        self.runtime._infer_rotations.side_effect = None
        self.runtime._infer_rotations.return_value = np.zeros((1, 3, 3))
        observations, _ = self.runtime.predict(self.frame, self.intrinsics)
        self.assertEqual(observations[0]["reason"], "invalid_rotation")

    def test_crop_channels_and_normalization_match_training(self) -> None:
        crop = np.full((224, 224, 3), [20, 40, 220], dtype=np.uint8)
        self.runtime.rotation_model = Mock(return_value=torch.tensor([[1., 0, 0, 0, 1, 0]]))
        rotations = CadPoseRuntime._infer_rotations(self.runtime, [crop], [1])
        batch, ids = self.runtime.rotation_model.call_args.args
        expected = (np.array([220, 40, 20]) / 255 - [.485, .456, .406]) / [.229, .224, .225]
        self.assertTrue(np.allclose(batch[0, :, 0, 0].numpy(), expected, atol=1e-6))
        self.assertEqual(ids.tolist(), [1])
        self.assertTrue(np.allclose(rotations[0], np.eye(3)))

    def test_invalid_intrinsics_rejected_before_segmenter(self) -> None:
        self.detections()
        with self.assertRaises(ValueError):
            self.runtime.predict(self.frame, np.zeros((3, 3)))
        self.runtime.segmenter.predict.assert_not_called()

    def test_missing_local_weights_fail_before_yolo_can_download(self) -> None:
        with self.assertRaises(FileNotFoundError):
            CadPoseRuntime("missing_local_segmentation.pt", "missing_local_rotation.pt", device="cpu")


if __name__ == "__main__":
    unittest.main()
