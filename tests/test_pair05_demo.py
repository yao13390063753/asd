"""Pair identity isolation and output provenance; no camera or model load."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pair05_demo import FixedPairTracker, json_tracks


def observation(cls, x):
    pose = np.eye(4)
    pose[:3, 3] = [x / 10000, 0, .03]
    return dict(class_id=cls, box=np.array([x, 40, x + 50, 100]), confidence=.9,
                mask=np.zeros((120, 320), bool), pose=pose, fit_error=.01)


class PairDemoTests(unittest.TestCase):
    def test_crossing_different_classes_does_not_relabel_slots(self):
        tracker = FixedPairTracker()
        tracker.update([observation(4, 30), observation(5, 180)], 0)
        first = tracker.update([observation(4, 30), observation(5, 180)], .1)
        self.assertEqual([(o["class_id"], o["track_id"]) for o in first], [(4, 5), (5, 6)])
        tracker.update([observation(4, 180), observation(5, 30)], .2)
        last = tracker.update([observation(4, 180), observation(5, 30)], .3)
        fresh = [o for o in last if not o["detection_held"]]
        self.assertEqual([(o["class_id"], o["track_id"]) for o in fresh], [(4, 5), (5, 6)])

    def test_missing_class_is_never_filled_from_other_class(self):
        tracker = FixedPairTracker()
        tracker.update([observation(4, 30), observation(4, 180), observation(7, 90)], 0)
        last = tracker.update([observation(4, 30), observation(4, 180)], .1)
        self.assertEqual(len(last), 1)
        self.assertEqual(last[0]["class_id"], 4)
        self.assertEqual(last[0]["track_id"], 5)

    def test_loss_expires_and_reset_does_not_leave_ghosts(self):
        tracker = FixedPairTracker()
        tracker.update([observation(4, 30)], 0)
        tracker.update([observation(4, 30)], .1)
        self.assertEqual(tracker.update([], .7), [])
        tracker.reset()
        self.assertEqual(tracker.update([], 1), [])

    def test_serialized_pose_keeps_held_status_and_excludes_pixels(self):
        item = observation(4, 30)
        item["pose_held"] = True
        result = json_tracks([item])[0]
        self.assertTrue(result["pose_held"])
        self.assertNotIn("mask", result)
        self.assertEqual(len(result["pose"]), 4)


if __name__ == "__main__":
    unittest.main()
