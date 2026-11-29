from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from pair05_scene import PairSceneRenderer  # noqa: E402


def square_mesh(offset_x=0):
    vertices = np.array([[-.03, -.03, 0], [.03, -.03, 0], [.03, .03, 0], [-.03, .03, 0]])
    vertices[:, 0] += offset_x
    return vertices, np.array([[0, 1, 2], [0, 2, 3]])


def ring_mesh():
    # Four actual quadrilateral bands; the central opening contains no triangles.
    outer = np.array([[-.03, -.03, 0], [.03, -.03, 0], [.03, .03, 0], [-.03, .03, 0]])
    inner = outer * .4
    vertices = np.vstack((outer, inner))
    faces = []
    for index in range(4):
        following = (index + 1) % 4
        faces.extend([[index, following, following + 4], [index, following + 4, index + 4]])
    return vertices, np.asarray(faces)


class PairSceneTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[500., 0, 160], [0, 500., 120], [0, 0, 1.]])
        self.pose = np.eye(4)
        self.pose[2, 3] = .3
        self.renderer = PairSceneRenderer({4: square_mesh(), 5: square_mesh()})

    def draw(self, tracks, renderer=None):
        return (renderer or self.renderer).render_virtual(tracks, self.K, 320, 240,
                                                         background=(0, 0, 0), grid=False)

    def test_triangle_hole_remains_open(self):
        renderer = PairSceneRenderer({4: ring_mesh()})
        image = self.draw({4: self.pose}, renderer)
        self.assertEqual(int(image[120, 160].sum()), 0)
        self.assertGreater(int(image[120, 200].sum()), 0)
        self.assertEqual(renderer.last_render_stats["faces_drawn"], 8)

    def test_camera_projection_uses_original_K_and_translation(self):
        baseline = self.draw({4: self.pose})
        moved_pose = self.pose.copy()
        moved_pose[0, 3] = .024  # 500 * .024 / .3 = 40 camera pixels
        moved = self.draw({4: moved_pose})
        def bounds(image):
            rows, columns = np.nonzero(np.any(image != 0, axis=2))
            return columns.min(), columns.max(), rows.min(), rows.max()
        before, after = bounds(baseline), bounds(moved)
        self.assertEqual(after[0] - before[0], 40)
        self.assertEqual(after[1] - before[1], 40)
        self.assertEqual(after[2:], before[2:])

    def test_does_not_recenter_original_cad_coordinates(self):
        renderer = PairSceneRenderer({4: square_mesh(offset_x=.024)})
        image = self.draw({4: self.pose}, renderer)
        _, columns = np.nonzero(np.any(image != 0, axis=2))
        self.assertAlmostEqual(float(columns.mean()), 200, delta=.2)

    def test_near_mesh_occludes_far_mesh_independent_of_track_order(self):
        far = self.pose.copy()
        far[2, 3] = .4
        image = self.draw([{ "class_id": 4, "pose": self.pose}, {"class_id": 5, "pose": far}])
        reverse = self.draw([{ "class_id": 5, "pose": far}, {"class_id": 4, "pose": self.pose}])
        self.assertTrue(np.array_equal(image, reverse))
        self.assertGreater(int(image[120, 160, 0]), int(image[120, 160, 2]))

    def test_empty_scene_clears_previous_geometry(self):
        self.draw({4: self.pose})
        empty = self.draw([])
        self.assertFalse(np.any(empty))
        self.assertEqual(self.renderer.last_render_stats["objects_drawn"], 0)

    def test_held_pose_is_muted_and_reported(self):
        fresh = self.draw([{"class_id": 4, "pose": self.pose}])
        held = self.draw([{"class_id": 4, "pose": self.pose, "pose_held": True}])
        self.assertGreater(int(fresh[120, 160].sum()), int(held[120, 160].sum()))
        self.assertEqual(self.renderer.last_render_stats["held_objects"], 1)

    def test_exact_scene_cache_reuses_but_invalidates_on_pose_hold_and_K(self):
        tracks = [{"class_id": 4, "pose": self.pose}]
        initial = self.draw(tracks)
        again = self.draw(tracks)
        self.assertTrue(np.array_equal(initial, again))
        self.assertTrue(self.renderer.last_render_stats["reused_same_pose_scene"])
        again[:] = 0
        self.assertTrue(np.array_equal(initial, self.draw(tracks)))
        tracks[0]["pose_held"] = True
        self.draw(tracks)
        self.assertFalse(self.renderer.last_render_stats["reused_same_pose_scene"])
        self.pose[0, 3] += .01
        self.draw(tracks)
        self.assertFalse(self.renderer.last_render_stats["reused_same_pose_scene"])
        self.K[0, 0] += 10
        self.draw(tracks)
        self.assertFalse(self.renderer.last_render_stats["reused_same_pose_scene"])

    def test_invalid_or_behind_camera_transform_is_not_rendered(self):
        for pose in (np.full((4, 4), np.nan), -self.pose, np.zeros((4, 4))):
            with self.subTest(pose=pose):
                self.assertFalse(np.any(self.draw({4: pose})))

    def test_both_compositor_panes_use_identical_letterbox(self):
        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        image = self.renderer.render(frame, [], self.K, {"state": "unknown"}, {"mode": "camera_estimate"})
        self.assertEqual(image.shape, (900, 1600, 3))
        left = self.renderer.last_letterboxes["camera"]
        right = self.renderer.last_letterboxes["virtual"]
        self.assertEqual(left[1:], right[1:])
        self.assertEqual(right[0] - left[0], 788)

    def test_frame_and_mesh_inputs_are_not_mutated(self):
        vertices, faces = square_mesh()
        before = vertices.copy()
        renderer = PairSceneRenderer({4: (vertices, faces)})
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        renderer.render(frame, [{"class_id": 4, "track_id": 1, "pose": self.pose,
                                 "box": [100, 70, 220, 170], "mask": np.ones((240, 320), bool)}],
                        self.K, {"state": "candidate"}, {"mode": "simulation_truth"})
        self.assertTrue(np.array_equal(vertices, before))
        self.assertTrue(np.all(frame == 120))


if __name__ == "__main__":
    unittest.main()
