"""CPU-only mask matching and validation selection safety checks."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import json
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_pair05_occlusion import load_occlusion_split, match_masks, scores, selection_checks, visibility_band


class OcclusionEvaluationTests(unittest.TestCase):
    def target(self, cls=4):
        mask = np.zeros((12, 12), dtype=bool)
        mask[2:8, 2:8] = True
        return {"class_id": cls, "mask": mask}

    def test_wrong_class_cannot_match_correct_mask(self):
        target = self.target(4)
        counts, matches = match_masks([5], [target["mask"]], [target])
        self.assertEqual(matches, [])
        self.assertEqual(counts[4]["fn"], 1)
        self.assertEqual(counts[5]["fp"], 1)

    def test_both_missing_counts_two_false_negatives(self):
        counts, matches = match_masks([], [], [self.target(4), self.target(5)])
        self.assertFalse(matches)
        self.assertEqual(counts[4]["fn"], 1)
        self.assertEqual(counts[5]["fn"], 1)

    def test_hand_only_predictions_are_false_positives(self):
        mask = self.target()["mask"]
        counts, matches = match_masks([4, 5], [mask, mask], [])
        self.assertFalse(matches)
        self.assertEqual(scores(counts[4] + counts[5])["fp"], 2)

    def test_duplicate_detection_matches_only_once(self):
        target = self.target()
        counts, matches = match_masks([4, 4], [target["mask"], target["mask"]], [target])
        self.assertEqual(len(matches), 1)
        self.assertEqual(counts[4], Counter(tp=1, fp=1, fn=0))

    def test_no_targets_and_no_predictions_has_finite_metrics(self):
        counts, _ = match_masks([], [], [])
        self.assertEqual(scores(counts[4] + counts[5]), {"tp": 0, "fp": 0, "fn": 0, "precision": 0, "recall": 0, "f1": 0})

    def test_visibility_boundaries_keep_heavy_cases(self):
        self.assertEqual(visibility_band(.85), "low_occlusion")
        self.assertEqual(visibility_band(.5), "moderate_occlusion")
        self.assertEqual(visibility_band(.15), "heavy_occlusion")
        self.assertEqual(visibility_band(.14), "extreme_occlusion")

    def test_visible_pixel_threshold_and_exclusions_are_explicit(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            root = Path(temporary)
            (root / "masks/val").mkdir(parents=True)
            (root / "meta/val").mkdir(parents=True)
            mask = np.zeros((12, 12), dtype=np.uint16)
            mask.reshape(-1)[:23] = 1
            mask.reshape(-1)[30:54] = 2
            cv2.imwrite(str(root / "masks/val/example.png"), mask)
            metadata = {"state": "inserted", "instances": [
                {"class_id": 4, "mask_id": 1, "visible_fraction": .12},
                {"class_id": 5, "mask_id": 2, "visible_fraction": .14},
                {"class_id": 4, "mask_id": 3, "visible_fraction": 0.0}]}
            (root / "meta/val/example.json").write_text(json.dumps(metadata), encoding="utf-8")
            (root / "sources.json").write_text(json.dumps({"sources": [{"stem": "example", "split": "val"}]}), encoding="utf-8")
            row = load_occlusion_split(root, "val")[0]
            self.assertEqual(row["tiny_targets_excluded"], 1)
            self.assertEqual(row["invisible_targets_excluded"], 1)
            self.assertEqual(len(row["targets"]), 1)
            self.assertEqual(row["targets"][0]["class_id"], 5)
            self.assertEqual(row["targets"][0]["band"], "extreme_occlusion")

    def test_selection_rejects_clean_regression_and_hand_fp(self):
        baseline = {"overall": {"f1": .6}, "both_detected": {"rate": .5}, "hand_only": {"false_positives_per_frame": .1}}
        candidate = deepcopy(baseline)
        candidate["overall"]["f1"] = .7
        old = {"overall": {"f1": .82}}
        self.assertTrue(all(selection_checks(candidate, old, baseline, old).values()))
        self.assertFalse(selection_checks(candidate, {"overall": {"f1": .78}}, baseline, old)["old_clean_f1_drop_at_most_.03"])
        candidate["hand_only"]["false_positives_per_frame"] = .21
        self.assertFalse(selection_checks(candidate, old, baseline, old)["hand_only_fp_increase_at_most_.10"])


if __name__ == "__main__":
    unittest.main()
