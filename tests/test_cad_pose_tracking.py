from __future__ import annotations

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cad_pose_tracking import PoseTracker


def pose(angle=0.0, x=0.0, z=1.0):
    result = np.eye(4)
    result[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, np.deg2rad(angle)]))[0]
    result[:3, 3] = [x, 0, z]
    return result


def observation(class_id=0, confidence=0.9, transform=None, box=(10, 10, 50, 50)):
    return dict(box=np.array(box, dtype=float), class_id=class_id, confidence=confidence,
                mask=np.ones((64, 64), dtype=bool), pose=transform,
                fit_error=0.03 if transform is not None else None,
                reason="ok" if transform is not None else "fit failed", color="red")


class PoseTrackerTests(unittest.TestCase):
    def confirmed(self, tracker=None, transform=None):
        tracker = tracker or PoseTracker()
        transform = pose() if transform is None else transform
        for now in (0.0, 0.03, 0.06):
            output = tracker.update([observation(transform=transform)], now)
        self.assertEqual(len(output), 1)
        return tracker, output[0]

    def test_start_requires_consecutive_confident_same_class_hits(self):
        tracker = PoseTracker()
        sequence = [(0, 0.4), (0, 0.9), (0, 0.9), (0, 0.4),
                    (0, 0.9), (1, 0.9), (1, 0.9)]
        for index, (class_id, confidence) in enumerate(sequence):
            self.assertEqual(tracker.update([observation(class_id, confidence)], index * 0.02), [])
        output = tracker.update([observation(1)], 0.14)
        self.assertEqual(output[0]["class_id"], 1)

    def test_missed_frame_breaks_initial_confirmation(self):
        tracker = PoseTracker()
        self.assertEqual(tracker.update([observation()], 0), [])
        self.assertEqual(tracker.update([observation()], 0.02), [])
        self.assertEqual(tracker.update([], 0.04), [])
        self.assertEqual(tracker.update([observation()], 0.06), [])
        self.assertEqual(tracker.update([observation()], 0.08), [])
        self.assertEqual(len(tracker.update([observation()], 0.10)), 1)

    def test_low_confidence_continues_confirmed_track(self):
        tracker, initial = self.confirmed()
        output = tracker.update([observation(confidence=0.35, transform=pose(x=0.01))], 0.09)[0]
        self.assertEqual(output["track_id"], initial["track_id"])
        self.assertFalse(output["detection_held"])
        self.assertFalse(output["pose_held"])
        self.assertGreater(output["pose"][0, 3], 0.0)

    def test_order_changes_preserve_geometric_ids(self):
        tracker = PoseTracker()
        left = observation(transform=pose(), box=(0, 0, 20, 20))
        right = observation(1, transform=pose(), box=(80, 0, 100, 20))
        for i in range(3):
            output = tracker.update([right, left] if i % 2 else [left, right], i * 0.03)
        ids = {item["class_id"]: item["track_id"] for item in output}
        output = tracker.update([right, left], 0.09)
        self.assertEqual({item["class_id"]: item["track_id"] for item in output}, ids)

    def test_class_switch_keeps_old_pose_until_fifth_hit_then_clears_it(self):
        tracker, initial = self.confirmed()
        replacement = observation(1, transform=pose(angle=90, z=2))
        replacement["color"] = "blue"
        for i in range(4):
            output = tracker.update([replacement], 0.08 + i * 0.02)[0]
            self.assertEqual(output["class_id"], 0)
            self.assertEqual(output["track_id"], initial["track_id"])
            np.testing.assert_allclose(output["pose"], initial["pose"])
            self.assertTrue(output["pose_held"])
            self.assertTrue(output["pose_pending"])
            self.assertEqual(output["color"], "red")
        output = tracker.update([observation(1)], 0.16)[0]
        self.assertEqual(output["class_id"], 1)
        self.assertIsNone(output["pose"])
        self.assertFalse(output["pose_held"])
        output = tracker.update([replacement], 0.18)[0]
        np.testing.assert_allclose(output["pose"], replacement["pose"])

    def test_class_switch_confirmation_resets_on_low_confidence_or_original_class(self):
        tracker, _ = self.confirmed()
        sequence = [(1, .9), (1, .9), (1, .35), (1, .9), (0, .9),
                    (1, .9), (1, .9), (1, .9), (1, .9)]
        for index, (class_id, confidence) in enumerate(sequence):
            output = tracker.update([observation(class_id, confidence)], .08 + .01 * index)[0]
            self.assertEqual(output["class_id"], 0)
        self.assertEqual(tracker.update([observation(1)], .18)[0]["class_id"], 1)

    def test_so3_smoothing_takes_short_path_through_180_degrees(self):
        tracker, initial = self.confirmed(transform=pose(angle=179))
        output = tracker.update([observation(transform=pose(angle=-179, x=.1),
                                             box=(12, 12, 52, 52))], .09)[0]
        relative = initial["pose"][:3, :3].T @ output["pose"][:3, :3]
        step = np.rad2deg(np.linalg.norm(cv2.Rodrigues(relative)[0]))
        self.assertAlmostEqual(step, .7, places=5)
        np.testing.assert_allclose(output["pose"][:3, :3].T @ output["pose"][:3, :3], np.eye(3), atol=1e-7)
        self.assertAlmostEqual(np.linalg.det(output["pose"][:3, :3]), 1.0)
        self.assertAlmostEqual(output["pose"][0, 3], .035)
        self.assertTrue(10 < output["box"][0] < 12)

    def test_rotation_jump_needs_three_consistent_frames(self):
        tracker, initial = self.confirmed()
        for now in (.09, .12):
            output = tracker.update([observation(transform=pose(angle=90))], now)[0]
            np.testing.assert_allclose(output["pose"], initial["pose"])
            self.assertTrue(output["pose_pending"])
            self.assertTrue(output["pose_held"])
        output = tracker.update([observation(transform=pose(angle=90))], .15)[0]
        np.testing.assert_allclose(output["pose"], pose(angle=90), atol=1e-7)
        self.assertFalse(output["pose_pending"])
        self.assertFalse(output["pose_held"])

    def test_translation_jump_and_inconsistent_candidates(self):
        tracker, initial = self.confirmed()
        for now, x in [(.08, .5), (.10, -.5), (.12, .5), (.14, .5)]:
            output = tracker.update([observation(transform=pose(x=x))], now)[0]
            np.testing.assert_allclose(output["pose"], initial["pose"])
        output = tracker.update([observation(transform=pose(x=.5))], .16)[0]
        self.assertAlmostEqual(output["pose"][0, 3], .5)

    def test_slow_frames_expire_pose_without_bypassing_pending_jump(self):
        tracker, _ = self.confirmed()
        new_pose = pose(angle=90)
        first = tracker.update([observation(transform=new_pose)], .16)[0]
        self.assertTrue(first["pose_held"])
        second = tracker.update([observation(transform=new_pose)], .26)[0]
        self.assertIsNone(second["pose"])
        self.assertTrue(second["pose_pending"])
        third = tracker.update([observation(transform=new_pose)], .36)[0]
        np.testing.assert_allclose(third["pose"], new_pose)
        self.assertFalse(third["pose_held"])
        self.assertFalse(third["pose_pending"])

    def test_candidate_consistency_is_pairwise_and_missing_pose_resets_it(self):
        tracker, _ = self.confirmed()
        for i, angle in enumerate([60, 75, 90]):
            output = tracker.update([observation(transform=pose(angle=angle))], .08 + .02 * i)[0]
            self.assertTrue(output["pose_pending"])
            np.testing.assert_allclose(output["pose"], pose())
        tracker.update([observation()], .14)
        self.assertTrue(tracker.update([observation(transform=pose(angle=90))], .16)[0]["pose_pending"])
        self.assertTrue(tracker.update([observation(transform=pose(angle=90))], .18)[0]["pose_pending"])

    def test_single_outlier_does_not_change_pose(self):
        tracker, initial = self.confirmed()
        tracker.update([observation(transform=pose(angle=120))], .09)
        output = tracker.update([observation(transform=pose())], .12)[0]
        np.testing.assert_allclose(output["pose"], initial["pose"])
        self.assertFalse(output["pose_pending"])

    def test_pose_hold_expires_and_stale_pose_cannot_block_reacquisition(self):
        for stale_duration in (.5, 1.0):
            with self.subTest(stale_duration=stale_duration):
                tracker, _ = self.confirmed()
                held = tracker.update([observation()], .20)[0]
                self.assertTrue(held["pose_held"])
                self.assertAlmostEqual(held["pose_age_s"], .14)
                expired = tracker.update([observation()], .25)[0]
                self.assertIsNone(expired["pose"])
                self.assertFalse(expired["pose_held"])
                for now in np.arange(.30, stale_duration + .07, .05):
                    tracker.update([observation()], float(now))
                new_pose = pose(angle=130, z=3)
                output = tracker.update([observation(transform=new_pose)], stale_duration + .10)[0]
                np.testing.assert_allclose(output["pose"], new_pose)
                self.assertFalse(output["pose_pending"])

    def test_lost_detection_has_no_mask_and_expires_by_frames(self):
        tracker, initial = self.confirmed()
        for now in (.09, .12, .15):
            output = tracker.update([], now)[0]
            self.assertEqual(output["track_id"], initial["track_id"])
            self.assertIsNone(output["mask"])
            self.assertTrue(output["detection_held"])
            self.assertTrue(output["pose_held"])
        self.assertEqual(tracker.update([], .18), [])

    def test_detection_hold_expires_by_time_even_with_few_frames(self):
        tracker, _ = self.confirmed()
        held = tracker.update([], .30)[0]
        self.assertTrue(held["detection_held"])
        self.assertIsNone(held["pose"])
        self.assertEqual(tracker.update([], .32), [])

    def test_slow_continuous_detections_confirm_and_keep_id_but_lost_boxes_expire(self):
        tracker = PoseTracker()
        self.assertEqual(tracker.update([observation(transform=pose())], 0.0), [])
        self.assertEqual(tracker.update([observation(transform=pose())], 0.4), [])
        confirmed = tracker.update([observation(transform=pose())], 0.8)[0]
        initial_id = confirmed["track_id"]
        self.assertFalse(confirmed["pose_held"])
        self.assertAlmostEqual(confirmed["pose_age_s"], 0.0)
        current = tracker.update([observation(transform=pose(x=.1))], 1.2)[0]
        self.assertEqual(current["track_id"], initial_id)
        np.testing.assert_allclose(current["pose"], pose(x=.1))
        self.assertFalse(current["pose_held"])
        self.assertEqual(tracker.update([], 1.6), [])

    def test_hidden_track_can_reassociate_until_match_retention_expires(self):
        tracker = PoseTracker()
        for now in (0.0, .4, .8):
            output = tracker.update([observation(transform=pose())], now)
        initial_id = output[0]["track_id"]
        self.assertEqual(tracker.update([], 1.2), [])
        returned = tracker.update([observation(transform=pose())], 1.3)[0]
        self.assertEqual(returned["track_id"], initial_id)
        self.assertFalse(returned["detection_held"])
        self.assertFalse(returned["pose_held"])
        self.assertEqual(tracker.update([], 1.7), [])
        self.assertEqual(tracker.update([observation(transform=pose())], 2.4), [])
        self.assertEqual(tracker.update([observation(transform=pose())], 2.8), [])
        replacement = tracker.update([observation(transform=pose())], 3.2)[0]
        self.assertNotEqual(replacement["track_id"], initial_id)

    def test_reacquisition_uses_current_mask_and_same_id(self):
        tracker, initial = self.confirmed()
        tracker.update([], .09)
        current = observation(transform=pose())
        current["mask"] = np.zeros((64, 64), dtype=bool)
        output = tracker.update([current], .12)[0]
        self.assertEqual(output["track_id"], initial["track_id"])
        self.assertIs(output["mask"], current["mask"])
        self.assertFalse(output["detection_held"])

    def test_reset_discards_pending_labels_and_pose_history(self):
        tracker, _ = self.confirmed()
        tracker.update([observation(1, transform=pose(angle=90))], .09)
        tracker.reset()
        self.assertEqual(tracker.update([observation(1)], 0), [])
        self.assertEqual(tracker.update([observation(1)], .03), [])
        output = tracker.update([observation(1)], .06)[0]
        self.assertEqual(output["class_id"], 1)
        self.assertIsNone(output["pose"])

    def test_invalid_pose_never_replaces_good_pose(self):
        tracker, initial = self.confirmed()
        bad = pose()
        bad[0, 0] = np.nan
        output = tracker.update([observation(transform=bad)], .09)[0]
        np.testing.assert_allclose(output["pose"], initial["pose"])
        self.assertTrue(output["pose_held"])
        self.assertEqual(output["reason"], "invalid rigid pose")


if __name__ == "__main__":
    unittest.main()
