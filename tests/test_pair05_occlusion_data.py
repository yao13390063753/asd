from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from generate_pair05_occlusion import (  # noqa: E402
    HAND_FAMILIES, PairOcclusionRenderer, articulated_hand, mask_polygon,
)


class OcclusionPolygonTests(unittest.TestCase):
    def test_single_instance_retains_hole_and_disconnected_fragments(self):
        mask = np.zeros((120, 160), np.uint8)
        mask[20:100, 15:80] = 1
        mask[40:75, 30:60] = 0  # a hand covers an interior region
        mask[35:85, 105:145] = 1
        polygon, quality = mask_polygon(mask)
        rebuilt = np.zeros_like(mask)
        cv2.fillPoly(rebuilt, [np.rint(polygon).astype(np.int32)], 1)
        self.assertEqual(rebuilt[55, 45], 0)
        self.assertEqual(rebuilt[55, 120], 1)
        self.assertGreater(quality["iou"], .98)
        self.assertEqual(quality["rings"], 3)

    def test_empty_mask_has_no_label(self):
        self.assertIsNone(mask_polygon(np.zeros((20, 20), bool))[0])

    def test_hand_has_four_articulated_fingers_and_opposed_thumb(self):
        hand, sleeve, metadata = articulated_hand(np.random.default_rng(15), "thumb_cross")
        self.assertEqual(metadata["digit_count"], 5)
        self.assertEqual([d["name"] for d in metadata["fingers"]], ["index", "middle", "ring", "little", "thumb"])
        self.assertTrue(all(len(d["joints_local_m"]) == 4 for d in metadata["fingers"]))
        self.assertGreater(len(hand.faces), 500)
        self.assertGreater(len(sleeve.faces), 20)

    def test_hand_families_are_disjoint_across_splits(self):
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            self.assertFalse(set(HAND_FAMILIES[left]) & set(HAND_FAMILIES[right]))


class OcclusionDepthRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.renderer = PairOcclusionRenderer(128)

    @classmethod
    def tearDownClass(cls):
        cls.renderer.close()

    def test_hand_only_cannot_become_false_bricks_at_antialiased_edges(self):
        sample = self.renderer.make_scene(2027019879, "hand_only", "thumb_cross")
        self.assertFalse(np.any(sample["mask"]))
        self.assertTrue(np.any(sample["occluder_mask"] == 3))
        self.assertEqual(sample["metadata"]["instances"], [])

    def test_visible_masks_are_subsets_of_amodal_and_exclude_hand(self):
        sample = self.renderer.make_scene(2027013897, "contact_mated", "pinch_left", target_band="moderate")
        self.assertEqual(sample["mask"].dtype, np.uint16)
        self.assertFalse(np.any((sample["mask"] > 0) & (sample["occluder_mask"] > 0)))
        for instance in sample["metadata"]["instances"]:
            visible = sample["mask"] == instance["mask_id"]
            full = sample["amodal_masks"][instance["mask_id"]]
            self.assertFalse(np.any(visible & ~full))
            self.assertGreaterEqual(instance["visible_fraction"], 0)
            self.assertLessEqual(instance["visible_fraction"], 1)
        self.assertEqual(sample["metadata"]["connection_label"], "connected")
        self.assertLessEqual(sample["metadata"]["hand_placement_attempts"], 4)

    def test_background_has_no_object_or_hand_labels(self):
        sample = self.renderer.make_scene(1239, "background", "open_grasp")
        self.assertFalse(np.any(sample["mask"]))
        self.assertFalse(np.any(sample["occluder_mask"]))
        self.assertEqual(sample["metadata"]["connection_label"], "unknown")


if __name__ == "__main__":
    unittest.main()
