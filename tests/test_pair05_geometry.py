from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pair05_geometry import PairAssemblyEstimator, demo_tracks, nominal_mating_transform


def pair_at_depth(depth=0.0018, socket_id="z_plus"):
    estimator = PairAssemblyEstimator()
    pose05 = np.eye(4)
    pose05[:3, 3] = [0, 0, 0.025]
    pose06 = pose05 @ nominal_mating_transform(estimator.config, socket_id, depth)
    return [{"class_id": cls, "track_id": i + 1, "confidence": 0.95,
             "pose": pose, "pose_age_s": 0.0, "detection_held": False,
             "pose_held": False, "pose_pending": False}
            for i, (cls, pose) in enumerate(((4, pose05), (5, pose06)))]


class PairGeometryTests(unittest.TestCase):
    def confirm(self, estimator, tracks, start=0.0):
        outputs = [estimator.update(tracks, start + t) for t in (0.0, 0.25, 0.51)]
        self.assertEqual(outputs[0]["state"], "candidate")
        self.assertEqual(outputs[1]["state"], "candidate")
        self.assertEqual(outputs[-1]["state"], "estimated_connected")
        return outputs[-1]

    def test_nominal_candidate_requires_time_and_exports_plain_json(self):
        result = self.confirm(PairAssemblyEstimator(), pair_at_depth())
        self.assertFalse(result["physical_connection_confirmed"])
        self.assertFalse(result["physical_scale_verified"])
        self.assertTrue(result["estimated"])
        self.assertEqual(result["connection_rule_id"], "aligned_contact_or_insertion_demo_v2")
        self.assertAlmostEqual(result["metrics"]["insertion_depth_m"], 0.0018)
        self.assertLess(result["metrics"]["radial_error_m"], 1e-10)
        json.dumps(result, allow_nan=False)

    def test_six_actual_socket_entrances_accept_coaxial_insertion(self):
        for socket in ("x_minus", "x_plus", "y_minus", "y_plus", "z_minus", "z_plus"):
            with self.subTest(socket=socket):
                result = self.confirm(PairAssemblyEstimator(), pair_at_depth(socket_id=socket))
                self.assertEqual(result["metrics"]["socket_connector"], socket)

    def test_common_camera_rotation_translation_does_not_change_geometry(self):
        tracks = pair_at_depth()
        angle = 0.63
        common = np.eye(4)
        common[:3, :3] = [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
        common[:3, 3] = [0.003, -0.002, 0.01]
        for track in tracks:
            track["pose"] = common @ track["pose"]
        self.confirm(PairAssemblyEstimator(), tracks)

    def test_aligned_contact_and_shallow_insertion_follow_user_demo_definition(self):
        for depth in (-0.00004, 0.0, 0.0001, 0.0005):
            with self.subTest(depth=depth):
                result = self.confirm(PairAssemblyEstimator(), pair_at_depth(depth))
                self.assertAlmostEqual(result["metrics"]["insertion_depth_m"], depth)
                self.assertFalse(result["physical_connection_confirmed"])

    def test_near_gap_misaligned_and_excess_depth_do_not_confirm(self):
        for depth, expected in ((-0.002, "separated"), (-0.00015, "candidate"),
                                (-0.000051, "candidate"), (0.0025, "separated")):
            with self.subTest(depth=depth):
                estimator = PairAssemblyEstimator()
                tracks = pair_at_depth(depth)
                for t in (0.0, 0.25, 0.51, 0.75):
                    self.assertEqual(estimator.update(tracks, t)["state"], expected)
        tracks = pair_at_depth()
        tracks[1]["pose"][1, 3] += 0.0008
        estimator = PairAssemblyEstimator()
        for t in (0.0, 0.25, 0.51):
            self.assertEqual(estimator.update(tracks, t)["state"], "separated")

    def test_lateral_contact_and_wrong_angle_at_contact_do_not_confirm(self):
        # Matching axial depth is insufficient if the pin contacts away from the
        # bore or points across it. These cases may be candidates, never success.
        lateral = pair_at_depth(0.0)
        lateral[1]["pose"][1, 3] += 0.0003
        angled = pair_at_depth(0.0)
        estimator = PairAssemblyEstimator()
        tip = np.asarray(estimator.config["models"]["4"]["connector"]["origin_model_m"])
        tip_camera = angled[0]["pose"][:3, :3] @ tip + angled[0]["pose"][:3, 3]
        angle = np.pi / 4
        rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        angled[0]["pose"][:3, :3] = rotation
        angled[0]["pose"][:3, 3] = tip_camera - rotation @ tip
        for tracks in (lateral, angled):
            estimator = PairAssemblyEstimator()
            for now in (0.0, 0.25, 0.51, 0.75):
                self.assertNotEqual(estimator.update(tracks, now)["state"], "estimated_connected")

    def test_occlusion_loss_clears_contact_and_does_not_fabricate_pose(self):
        estimator = PairAssemblyEstimator()
        tracks = pair_at_depth(0.0)
        self.confirm(estimator, tracks)
        occluded = copy.deepcopy(tracks)
        occluded[1].update(pose=None, pose_age_s=None)
        before05 = occluded[0]["pose"].copy()
        result = estimator.update(occluded, 0.6)
        self.assertEqual(result["state"], "unknown")
        self.assertEqual(result["confirmation_progress"], 0.0)
        self.assertEqual(result["confirmation_samples"], 0)
        self.assertEqual(result["metrics"], {})
        self.assertIsNone(occluded[1]["pose"])
        np.testing.assert_array_equal(occluded[0]["pose"], before05)
        self.assertEqual(estimator.update(tracks, 0.7)["state"], "candidate")

    def test_wrong_axis_is_not_connection_even_when_pin_tip_is_inside_cube(self):
        tracks = pair_at_depth()
        # Turn the pin 45 degrees about its tip, preserving the tip position.
        estimator = PairAssemblyEstimator()
        pin = estimator.config["models"]["4"]["connector"]
        tip = np.asarray(pin["origin_model_m"])
        original_tip = tracks[0]["pose"][:3, :3] @ tip + tracks[0]["pose"][:3, 3]
        angle = np.pi / 4
        rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        tracks[0]["pose"][:3, :3] = rotation
        tracks[0]["pose"][:3, 3] = original_tip - rotation @ tip
        for t in (0.0, 0.25, 0.51):
            self.assertNotEqual(estimator.update(tracks, t)["state"], "estimated_connected")

    def test_missing_held_stale_pending_low_confidence_reset_to_unknown(self):
        mutations = [
            lambda tracks: tracks.pop(),
            lambda tracks: tracks[0].update(detection_held=True),
            lambda tracks: tracks[0].update(pose_held=True),
            lambda tracks: tracks[0].update(pose_pending=True),
            lambda tracks: tracks[0].update(pose_age_s=0.2),
            lambda tracks: tracks[0].update(confidence=0.1),
            lambda tracks: tracks[0].pop("pose_age_s"),
            lambda tracks: tracks[0].update(pose=None),
            lambda tracks: tracks.append(copy.deepcopy(tracks[0])),
        ]
        for mutate in mutations:
            estimator = PairAssemblyEstimator()
            tracks = pair_at_depth()
            self.confirm(estimator, tracks)
            bad = copy.deepcopy(tracks)
            mutate(bad)
            self.assertEqual(estimator.update(bad, 0.6)["state"], "unknown")
            self.assertEqual(estimator.update(tracks, 0.7)["state"], "candidate")

    def test_id_change_long_gap_and_duplicate_time_reset_confirmation(self):
        for mode in ("id", "gap", "time"):
            estimator = PairAssemblyEstimator()
            tracks = pair_at_depth()
            self.confirm(estimator, tracks)
            if mode == "id":
                tracks[0]["track_id"] = 3
                self.assertEqual(estimator.update(tracks, 0.6)["state"], "candidate")
            elif mode == "gap":
                self.assertEqual(estimator.update(tracks, 1.5)["state"], "candidate")
            else:
                self.assertEqual(estimator.update(tracks, 0.51)["state"], "unknown")

    def test_nearby_boxes_are_not_inputs_and_no_pose_is_modified(self):
        tracks = pair_at_depth(-0.002)
        before = [item["pose"].copy() for item in tracks]
        for item in tracks:
            item["box"] = [0, 0, 100, 100]
        result = PairAssemblyEstimator().update(tracks, 0)
        self.assertEqual(result["state"], "separated")
        for item, original in zip(tracks, before):
            np.testing.assert_array_equal(item["pose"], original)

    def test_synthetic_animation_reaches_states_and_remains_labeled(self):
        estimator = PairAssemblyEstimator()
        states = set()
        for now in np.arange(0, 22, 0.1):
            tracks, stage = demo_tracks(float(now))
            self.assertTrue(stage)
            self.assertTrue(all(item["source"] == "synthetic_known_truth" for item in tracks))
            states.add(estimator.update(tracks, float(now))["state"])
        self.assertEqual(states, {"separated", "candidate", "estimated_connected"})


if __name__ == "__main__":
    unittest.main()
