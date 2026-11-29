"""Camera calibration and honest preview output checks (no physical camera)."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cad_pose_demo import camera_parameters, frame_intrinsics, render_preview


class CadPreviewTests(unittest.TestCase):
    def test_missing_calibration_requires_explicit_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.yaml"
            with self.assertRaises(ValueError):
                camera_parameters(path, False)
            self.assertIsNone(camera_parameters(path, True))

    def test_invalid_camera_intrinsics_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.yaml"
            path.write_text(yaml.safe_dump({"image_width": 640, "image_height": 480,
                                           "camera_matrix": [[0, 0, 320], [0, 700, 240], [0, 0, 1]]}))
            with self.assertRaises(ValueError):
                camera_parameters(path, False)

    def test_scaled_camera_and_undistorted_projection_use_same_pixel_coordinates(self):
        original = np.array([[700, 0, 320], [0, 720, 240], [0, 0, 1]], dtype=float)
        calibration = {"matrix": original, "image_width": 640, "image_height": 480}
        scaled = frame_intrinsics(calibration, 320, 240, 60)
        point = np.array([0.1, 0.05, 0.8])
        np.testing.assert_allclose((scaled @ point)[:2] / point[2], (original @ point)[:2] / point[2] / 2)

    def render(self, pose, held=False):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        points = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                           [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], dtype=float) * 0.01
        item = {"box": np.array([100,70,200,170]), "class_id": 0, "confidence": 0.8,
                "mask": None, "pose": pose, "fit_error": None, "reason": "test", "track_id": 7,
                "detection_held": held, "pose_held": held, "pose_age_s": 0.1 if held else 0}
        return render_preview(frame, [item], {0:points}, frame_intrinsics(None,320,240,60),
                              np.array([0,0,320,240]), True, 15, 0.5, {"raw_detections":1}, True)

    def test_failed_pose_does_not_publish_fake_coordinates(self):
        _, records = self.render(None)
        self.assertEqual(records[0]["pose_status"], "not_solved")
        self.assertNotIn("translation_mm", records[0])

    def test_held_pose_is_explicitly_labelled_and_records_rotation(self):
        transform = np.eye(4)
        transform[2,3] = 0.2
        canvas, records = self.render(transform, held=True)
        self.assertGreater(canvas.shape[1], 320)
        self.assertEqual(records[0]["pose_status"], "held")
        self.assertEqual(records[0]["track_id"], 7)
        np.testing.assert_allclose(records[0]["translation_mm"], [0,0,200])

    def test_behind_camera_pose_is_not_presented_as_successful(self):
        transform = np.eye(4)
        transform[2,3] = -0.2
        _, records = self.render(transform)
        self.assertEqual(records[0]["pose_status"], "not_solved")
        self.assertNotIn("translation_mm", records[0])


if __name__ == "__main__":
    unittest.main()
