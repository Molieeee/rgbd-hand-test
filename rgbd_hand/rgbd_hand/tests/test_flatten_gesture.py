"""四指并拢/拇指外张手势与局部整平笔刷回归。"""
import unittest

import numpy as np

from interaction.flatten_controller import FlattenController
from interaction.gesture_fsm import GestureFSM
from interaction.sculpt import (
    MAX_FLATTEN_STEP_M,
    BrushCommand,
    PickResult,
    Selection,
    apply_brush,
    flatten,
)


def flatten_hand(spread=False, pinched=False):
    points = np.zeros((21, 3), dtype=np.float64)
    points[0] = [0.0, 0.0, 0.5]
    points[5] = [-.030, .035, .5]
    points[9] = [0.0, .045, .5]
    points[17] = [.040, .035, .5]
    if spread:
        x = np.array([-.040, -.013, .014, .041])
    else:
        x = np.array([-.012, -.004, .004, .012])
    for index, tip_x in zip((8, 12, 16, 20), x):
        points[index] = [tip_x, .145, .5]
    points[4] = [-.016, .145, .5] if pinched else [-.120, .080, .5]
    return points


def bump_grid():
    vertices = np.array(
        [[x, y, 0.0] for y in range(3) for x in range(3)],
        dtype=np.float64,
    )
    vertices[4, 2] = .010
    triangles = np.array(
        [[0, 1, 3], [1, 4, 3], [1, 2, 4], [2, 5, 4],
         [3, 4, 6], [4, 7, 6], [4, 5, 7], [5, 8, 7]],
        dtype=np.int32,
    )
    return vertices, triangles


class FakeClay:
    def __init__(self, vertices, triangles):
        self._vertices = vertices.copy()
        self.initial_vertices = vertices.copy()
        self.triangles = triangles.copy()
        self.pose_scene = np.eye(4)
        self.version = 0

    @property
    def vertices_local(self):
        return self._vertices.copy()

    def set_vertices(self, vertices):
        vertices = np.asarray(vertices, dtype=np.float64)
        if not np.array_equal(vertices, self._vertices):
            self._vertices = vertices.copy()
            self.version += 1


class FlattenGestureTests(unittest.TestCase):
    def test_four_fingers_together_and_thumb_open_enter_with_hysteresis(self):
        fsm = GestureFSM()
        hand = flatten_hand()
        states = [fsm.update(hand) for _ in range(3)]
        self.assertFalse(states[0].flattening)
        self.assertTrue(states[-1].flattening)
        self.assertIsNotNone(states[-1].flatten_point)
        self.assertAlmostEqual(np.linalg.norm(states[-1].flatten_normal), 1.0, places=12)

        for _ in range(4):
            self.assertTrue(fsm.update(hand).flattening)
        released = [fsm.update(flatten_hand(spread=True)) for _ in range(5)]
        self.assertTrue(released[3].flattening)
        self.assertFalse(released[4].flattening)

    def test_pinches_are_not_flatten_gestures(self):
        fsm = GestureFSM()
        for _ in range(12):
            state = fsm.update(flatten_hand(pinched=True))
        self.assertFalse(state.flattening)


class FlattenBrushTests(unittest.TestCase):
    def test_flatten_moves_local_bump_toward_contact_plane(self):
        vertices, triangles = bump_grid()
        original = vertices.copy()
        selection = Selection(
            mask=np.ones(len(vertices), dtype=bool),
            indices=np.arange(len(vertices), dtype=np.int64),
            weights=np.ones(len(vertices)),
            distances_m=np.zeros(len(vertices)),
            source_index=4,
        )
        pick = PickResult(True, 0, np.array([1.0, 1.0, 0.0]),
                          np.array([0.0, 0.0, 1.0]), 0.0, 0)
        result = flatten(
            vertices,
            pick,
            BrushCommand("flatten", 10.0, 1.0, .05, 3),
            selection=selection,
            max_flatten_step_m=None,
            max_stroke_depth_m=None,
        )
        self.assertTrue(result.applied)
        self.assertLess(result.vertices[4, 2], vertices[4, 2])
        self.assertAlmostEqual(result.vertices[:, 2].mean(), 1.0 / 9.0, places=12)
        np.testing.assert_array_equal(vertices, original)
        self.assertEqual((result.tool, result.stroke_id), ("flatten", 3))

    def test_flatten_step_is_clamped_and_dispatch_works(self):
        vertices, triangles = bump_grid()
        pick = PickResult(True, 0, np.array([1.0, 1.0, 0.0]),
                          np.array([0.0, 0.0, 1.0]), 0.0, 0)
        command = BrushCommand("flatten", 10.0, 1.0, 1.0, 4)
        result = apply_brush(
            vertices,
            pick,
            command,
            selection=Selection(
                mask=np.ones(len(vertices), dtype=bool),
                indices=np.arange(len(vertices), dtype=np.int64),
                weights=np.ones(len(vertices)),
                distances_m=np.zeros(len(vertices)),
                source_index=4,
            ),
            max_flatten_step_m=MAX_FLATTEN_STEP_M,
            max_stroke_depth_m=None,
        )
        self.assertTrue(result.applied)
        self.assertLessEqual(result.max_displacement_m, MAX_FLATTEN_STEP_M + 1e-12)

    def test_controller_maps_contact_and_stops_when_hand_leaves(self):
        vertices, triangles = bump_grid()
        clay = FakeClay(vertices, triangles)
        controller = FlattenController(clay, radius_m=1.2, contact_tolerance_m=.2)
        contact = vertices[4]
        active = controller.apply(contact, np.array([0.0, 0.0, 1.0]), .05)
        self.assertTrue(active.active)
        self.assertTrue(active.applied)
        self.assertLess(clay.vertices_local[4, 2], vertices[4, 2])

        inactive = controller.apply(
            np.array([100.0, 100.0, 100.0]),
            np.array([0.0, 0.0, 1.0]),
            .05,
        )
        self.assertFalse(inactive.active)
        self.assertFalse(controller.active)


if __name__ == "__main__":
    unittest.main()
