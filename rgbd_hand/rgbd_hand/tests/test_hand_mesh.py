import unittest

import numpy as np

from render.hand_mesh import SolidHandVisual, PINCH_COLOR, HAND_COLOR, FLATTEN_COLOR
from render.hand_asset import load_hand_asset, deform_hand, demo_hand_points
from render.scene import to_scene
from workbench_ui import demo_hand


class FakeVisualizer:
    def __init__(self):
        self.added = []

    def add_geometry(self, mesh, reset_bounding_box=False):
        self.added.append(mesh)

    def remove_geometry(self, mesh, reset_bounding_box=False):
        self.added.remove(mesh)

    def update_geometry(self, mesh):
        pass


class HandMeshTests(unittest.TestCase):
    def test_pose_updates_same_geometry_and_highlights_pinch(self):
        vis = FakeVisualizer()
        hand = SolidHandVisual(vis)
        points = to_scene(np.asarray(demo_hand()))
        self.assertTrue(hand.update(points))
        mesh = hand.mesh
        before = np.asarray(mesh.vertices).copy()
        triangles = np.asarray(mesh.triangles).copy()
        self.assertGreater(len(before), 1000)
        offset = np.array([.1, -.02, .03])
        hand.update(points + offset)
        np.testing.assert_allclose(np.asarray(mesh.vertices), before + offset, atol=1e-10)
        hand.update(to_scene(np.asarray(demo_hand(pinching=True))), True)
        self.assertIs(mesh, hand.mesh)
        self.assertEqual(len(vis.added), 1)
        np.testing.assert_array_equal(np.asarray(mesh.triangles), triangles)
        colors = np.asarray(mesh.vertex_colors)
        self.assertTrue(np.any(np.linalg.norm(colors-HAND_COLOR, axis=1) > .01))
        self.assertGreaterEqual(HAND_COLOR.min(), .85)
        self.assertTrue(np.isfinite(np.asarray(mesh.vertex_normals)).all())

    def test_missing_invalid_and_reappearing_hand(self):
        vis = FakeVisualizer()
        hand = SolidHandVisual(vis)
        points = to_scene(np.asarray(demo_hand()))
        hand.update(points)
        hand.remove()
        self.assertFalse(vis.added)
        hand.update(points)
        self.assertEqual(len(vis.added), 1)
        self.assertFalse(hand.update(np.full((21, 3), np.nan)))
        self.assertFalse(vis.added)
        hand.update(points)
        self.assertEqual(len(vis.added), 1)
        hand.update(np.zeros((21, 3)))
        self.assertTrue(np.isfinite(np.asarray(hand.mesh.vertices)).all())
        self.assertTrue(np.isfinite(np.asarray(hand.mesh.vertex_normals)).all())

    def test_flattening_highlights_glove_without_rebuilding_mesh(self):
        vis = FakeVisualizer()
        hand = SolidHandVisual(vis)
        points = to_scene(np.asarray(demo_hand()))
        self.assertTrue(hand.update(points))
        mesh = hand.mesh
        self.assertTrue(hand.update(points, flattening=True))
        self.assertIs(hand.mesh, mesh)
        np.testing.assert_allclose(
            np.asarray(mesh.vertex_colors),
            np.tile(FLATTEN_COLOR, (len(mesh.vertices), 1)),
            atol=1e-12,
        )

    def test_both_hands_and_scale_have_finite_surfaces(self):
        for mirror in (-1, 1):
            for scale in (.65, 1.2):
                points = np.asarray(demo_hand())
                points[:, 0] *= mirror
                hand = SolidHandVisual(FakeVisualizer())
                hand.update(to_scene(points * scale))
                self.assertTrue(np.isfinite(np.asarray(hand.mesh.vertices)).all())
                self.assertTrue(np.isfinite(np.asarray(hand.mesh.vertex_normals)).all())

    def test_real_asset_bind_pose_and_demo_bone_lengths(self):
        for label in ("left", "right"):
            asset = load_hand_asset(label)
            np.testing.assert_allclose(deform_hand(asset, asset["reference"]), asset["vertices"], atol=1e-6)
            self.assertGreater(len(asset["vertices"]), 1000)
            self.assertLess(len(asset["vertices"]), 2000)
        opened, pinched = demo_hand_points(False), demo_hand_points(True)
        for chain in ((1, 2, 3, 4), (5, 6, 7, 8)):
            np.testing.assert_allclose(np.linalg.norm(np.diff(opened[list(chain)], axis=0), axis=1),
                                       np.linalg.norm(np.diff(pinched[list(chain)], axis=0), axis=1), atol=1e-8)
        self.assertLess(np.linalg.norm(pinched[4]-pinched[8]), .005)

    def test_collapsed_landmarks_are_hidden(self):
        vis = FakeVisualizer()
        hand = SolidHandVisual(vis)
        points = to_scene(demo_hand_points())
        no_width = points.copy()
        no_width[17] = no_width[5]
        no_length = points.copy()
        no_length[9] = no_length[0]
        for invalid in (np.full((21, 3), [.1, .2, .3]), no_width, no_length):
            hand.update(points)
            self.assertFalse(hand.update(invalid))
            self.assertFalse(vis.added)
            self.assertTrue(hand.update(points))
            self.assertEqual(len(vis.added), 1)

    def test_left_right_switch_reuses_mesh_and_matches_assets(self):
        vis = FakeVisualizer()
        hand = SolidHandVisual(vis)
        mesh = hand.mesh
        for label in ("right", "left", "right"):
            asset = load_hand_asset(label)
            hand.update(asset["reference"], handedness=label)
            self.assertIs(hand.mesh, mesh)
            self.assertEqual(len(vis.added), 1)
            np.testing.assert_allclose(np.asarray(mesh.vertices), asset["vertices"], atol=1e-6)
            np.testing.assert_array_equal(np.asarray(mesh.triangles), asset["triangles"])

    def test_rigid_rotation_preserves_hand_shape(self):
        points = to_scene(demo_hand_points(True))
        asset = load_hand_asset("right")
        original = deform_hand(asset, points)
        for axis in ([1, 0, 0], [0, 1, 0], [0, 0, 1]):
            axis = np.asarray(axis, dtype=float)
            cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            rotation = np.eye(3) + np.sin(.8)*cross + (1-np.cos(.8))*(cross@cross)
            offset = np.array([.03, -.05, .08])
            actual = deform_hand(asset, points@rotation.T+offset)
            np.testing.assert_allclose(actual, original@rotation.T+offset, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
