"""Bounded capture and label metadata checks; never open a camera."""
from pathlib import Path
import sys
import tempfile
import unittest
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect_pair_demo import (ClipState, MIN_FREE_BYTES, MAX_CLIPS, central_roi,
                               normalize_roi, parser, write_json)


class PairCaptureTests(unittest.TestCase):
    def model(self):
        return ClipState(4, 4, "完全插入并稳定固定")

    def arm(self, state):
        return state.arm(10.0, MIN_FREE_BYTES, (640, 480), central_roi(640, 480))

    def test_requires_pair_range_and_physical_rule(self):
        for a, b, rule in ((0, 1, "rule"), (1, 21, "rule"), (1, 2, "  ")):
            with self.assertRaises(ValueError):
                ClipState(a, b, rule)
        self.assertEqual(self.model().class_a, self.model().class_b)

    def test_no_frames_until_explicit_arm_and_completed_countdown(self):
        state = self.model()
        self.assertFalse(state.frame_due(20.0))
        metadata = self.arm(state)
        self.assertFalse(state.frame_due(12.9))
        self.assertFalse(metadata["valid_example"])
        with self.assertRaises(ValueError):
            state.begin(12.9)
        state.begin(13.0)
        self.assertTrue(state.frame_due(13.0))

    def test_labels_and_split_cannot_change_during_clip(self):
        state = self.model()
        state.select_state(4)
        state.toggle_split()
        metadata = self.arm(state)
        self.assertFalse(state.select_state(5))
        self.assertFalse(state.toggle_split())
        self.assertEqual(metadata["state"], "below_connection_standard")
        self.assertFalse(metadata["connected"])
        self.assertEqual(metadata["split"], "test")

    def test_uncertain_is_not_given_a_connection_label(self):
        state = self.model()
        state.select_state(6)
        self.assertIsNone(self.arm(state)["connected"])

    def test_connection_label_uses_supplied_rule_not_full_insertion(self):
        state = ClipState(4, 4, "开始插入即算连接")
        state.select_state(5)
        data = self.arm(state)
        self.assertTrue(data["connected"])
        self.assertEqual(data["connection_rule"], "开始插入即算连接")
        self.assertNotIn("fully_connected", data)

    def test_rate_and_duration_limits_and_partial_invalidation(self):
        state = self.model()
        self.arm(state)
        state.begin(13.0)
        state.note_frame(13.0)
        self.assertFalse(state.frame_due(13.05))
        self.assertFalse(state.frame_due(21.0))
        data = state.finish(16.0, "user_stopped_early")
        self.assertFalse(data["completed"])
        self.assertFalse(data["capture_completed"])
        self.assertFalse(data["valid_example"])
        self.assertEqual(data["quality_reason"], "incomplete_capture")
        self.assertEqual(data["frame_times_s"], [0.0])
        self.assertTrue(state.toggle_split())

    def test_normal_completion_persists_independent_clip_metadata(self):
        state = self.model()
        state.select_state(5)
        first = self.arm(state)
        state.begin(13.0)
        for index in range(800):
            now = 13.0 + index * .01
            if state.frame_due(now):
                state.note_frame(now)
        data = state.finish(21.0, "duration_reached")
        self.assertTrue(data["completed"])
        self.assertTrue(data["capture_completed"])
        self.assertTrue(data["valid_example"])
        self.assertEqual(data["quality_reason"], "ok")
        self.assertTrue(data["connected"])
        self.assertGreater(data["frame_count"], 60)
        self.assertLessEqual(data["frame_count"], 80)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            path = Path(temporary) / "metadata.json"
            write_json(path, data)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), data)
        second = self.arm(state)
        self.assertEqual(first["session_id"], second["session_id"])
        self.assertNotEqual(first["clip_id"], second["clip_id"])

    def test_completed_duration_with_starved_frames_is_invalid(self):
        state = self.model()
        self.arm(state)
        state.begin(13.0)
        for index in range(39):
            state.note_frame(13.0 + index * .2)
        data = state.finish(21.0, "duration_reached")
        self.assertTrue(data["capture_completed"])
        self.assertTrue(data["completed"])
        self.assertFalse(data["valid_example"])
        self.assertEqual(data["stop_reason"], "duration_reached")
        self.assertEqual(data["quality_reason"], "insufficient_frames")

    def test_minimum_frame_count_is_accepted_only_after_full_duration(self):
        state = self.model()
        self.arm(state)
        state.begin(13.0)
        for index in range(40):
            state.note_frame(13.0 + index * .2)
        data = state.finish(21.0, "duration_reached")
        self.assertTrue(data["valid_example"])
        self.assertEqual(data["quality_reason"], "ok")

    def test_cancelled_countdown_and_camera_failure_are_invalid(self):
        for reason in ("user_quit", "camera_read_failed", "runtime_error"):
            state = self.model()
            self.arm(state)
            data = state.finish(12.0, reason)
            self.assertFalse(data["completed"])
            self.assertFalse(data["valid_example"])
            self.assertEqual(data["frame_count"], 0)

    def test_disk_and_session_caps(self):
        state = self.model()
        with self.assertRaises(ValueError):
            state.arm(1.0, MIN_FREE_BYTES - 1, (640, 480), (0, 0, 100, 100))
        self.assertEqual(state.phase, "idle")
        state.clips_started = MAX_CLIPS
        with self.assertRaises(ValueError):
            self.arm(state)

    def test_roi_is_central_even_and_bounded(self):
        self.assertEqual(central_roi(640, 480), (96, 72, 448, 336))
        self.assertEqual(normalize_roi((630, 470, 30, 30), 640, 480), (630, 470, 10, 10))
        with self.assertRaises(ValueError):
            normalize_roi((800, 800, 30, 30), 640, 480)

    def test_cli_defaults_without_camera_dependencies(self):
        args = parser().parse_args(["--class-a", "1", "--class-b", "20", "--connection-rule", "rule"])
        self.assertTrue(args.show)
        self.assertEqual(args.source, 0)
        self.assertEqual(args.output, Path("data/real_pair_demo"))


if __name__ == "__main__":
    unittest.main()
