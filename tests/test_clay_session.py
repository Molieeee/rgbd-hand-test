import unittest
from unittest.mock import patch

import numpy as np

from clay_runtime import ClaySession
import main


class ClaySessionTests(unittest.TestCase):
    def test_minimized_preview_keeps_last_valid_frame(self):
        from clay_runtime import preview_frame
        image = np.zeros((64, 64, 3))
        image[32:] = .6
        previous, suspended = preview_frame(image)
        self.assertFalse(suspended)
        retained, suspended = preview_frame(np.full((64, 64, 3), .15), previous)
        self.assertTrue(suspended)
        self.assertIs(retained, previous)
        retained, suspended = preview_frame(np.zeros((0, 0, 3)), previous)
        self.assertTrue(suspended)
        self.assertIs(retained, previous)

    def test_clay_sits_on_turntable_and_grid_starts_hidden(self):
        from render.studio import TURNTABLE_HEIGHT
        session = ClaySession(table_top=.2)
        bottom = session.clay.pose_scene[1, 3] - session.clay.height / 2
        self.assertAlmostEqual(bottom, -.2 + TURNTABLE_HEIGHT)
        self.assertFalse(session.grid)

    def test_pause_reset_and_boolean_carve(self):
        session = ClaySession()
        session.action({"type": "configure", "brush_radius_m": .03, "demo_depth_m": .01})
        tip = np.array([0.0, 0.0, -session.clay.radius])
        direction = np.array([0.0, 0.0, 1.0])
        initial_vertices = len(session.clay.vertices_local)
        self.assertTrue(session.carve_at(
            tip, direction, radius=.015, depth=.002))
        self.assertGreater(session.snapshot()["changed_vertices"], 0)
        self.assertTrue(session.snapshot()["boolean_clay"])
        self.assertGreater(session.clay.topology_version, 0)
        self.assertNotEqual(len(session.clay.vertices_local), initial_vertices)
        session.action({"type": "turn", "angle": .4})
        session.action({"type": "pause"})
        version = session.clay.version
        self.assertFalse(session.carve_at(
            tip, direction, radius=.015, depth=.002))
        self.assertEqual(session.clay.version, version)
        session.action({"type": "reset"})
        self.assertFalse(session.running)
        self.assertEqual(session.snapshot()["changed_vertices"], 0)
        np.testing.assert_array_equal(session.clay.pose_scene, session.initial_pose)
        session.action({"type": "start"})
        self.assertTrue(session.carve_at(
            tip, direction, radius=.015, depth=.002))
        self.assertGreater(session.snapshot()["changed_vertices"], 0)

    def test_fixed_dent_and_flatten_are_disabled_in_boolean_mode(self):
        session = ClaySession()
        version = session.clay.version
        session.action({"type": "dent"})
        self.assertIn("布尔切削", session.message)
        self.assertEqual(session.clay.version, version)
        session.action({"type": "demo_flatten"})
        self.assertIn("布尔切削", session.message)
        self.assertEqual(session.clay.version, version)
        self.assertTrue(session.snapshot()["boolean_clay"])

    def test_wide_blade_uses_the_full_blade_line_for_contact_and_shaving(self):
        session = ClaySession()
        radius = session.clay.radius
        blade_root = np.array([0.0, -.025, -radius])
        blade_tip = np.array([0.0, .025, -radius])
        self.assertTrue(session.blade_touches_clay(blade_root, blade_tip))
        outside_tip = np.array([0.0, .025, -radius - .010])
        self.assertTrue(session.blade_touches_clay(blade_root, outside_tip))
        self.assertFalse(session.blade_touches_clay(outside_tip, outside_tip))

        initial_vertices = len(session.clay.vertices_local)
        initial_topology = session.clay.topology_version
        self.assertTrue(session.shave_line_at(
            blade_root, blade_tip, blade_root, blade_tip, depth_m=.0015))
        self.assertGreater(session.clay.topology_version, initial_topology)
        self.assertNotEqual(len(session.clay.vertices_local), initial_vertices)
        cut_points = session.clay.vertices_local[
            (np.abs(session.clay.vertices_local[:, 1]) < .04)
            & (session.clay.vertices_local[:, 2] > -radius + .0001)
            & (session.clay.vertices_local[:, 2] < -radius + .006)
        ]
        self.assertGreater(np.ptp(cut_points[:, 1]), .035)
        self.assertGreater(session.snapshot()["changed_vertices"], 0)

        session.action({"type": "pause"})
        version = session.clay.version
        self.assertFalse(session.shave_line_at(
            blade_root, blade_tip, blade_root, blade_tip, depth_m=.0015))
        self.assertEqual(session.clay.version, version)

    def test_parameters_are_clamped_and_invalid_values_rejected(self):
        session = ClaySession()
        session.action({"type": "configure", "brush_radius_m": 1, "demo_depth_m": -1})
        self.assertEqual(session.radius_m, .01)
        self.assertEqual(session.depth_m, .001)
        with self.assertRaises(ValueError):
            session.action({"type": "configure", "brush_radius_m": float("nan")})
        self.assertEqual(session.radius_m, .01)

    def test_tool_rack_and_cube_demo_share_one_snapshot(self):
        session = ClaySession()
        session.action({"type": "tool_hover", "tool": "knife"})
        self.assertEqual(session.snapshot()["tool_hovered"], "knife")
        session.action({"type": "tool_select", "tool": "knife"})
        self.assertEqual(session.snapshot()["tool_selected"], "knife")

        session.action({"type": "demo_cube"})
        snapshot = session.snapshot()
        self.assertTrue(snapshot["object"]["grabbed"])
        self.assertEqual(snapshot["object"]["kind"], "cube")
        self.assertEqual(snapshot["tool_shelf"], [
            {"name": "knife", "label": "刻刀"},
            {"name": "wide_knife", "label": "宽刃刻刀"},
        ])

        session.action({"type": "demo_cube"})
        self.assertFalse(session.snapshot()["object"]["grabbed"])
        session.update_cube([], .8)
        self.assertLess(
            session.object_T[1, 3],
            session.initial_object_T[1, 3],
        )

        session.action({"type": "reset"})
        snapshot = session.snapshot()
        self.assertFalse(snapshot["object"]["grabbed"])
        self.assertIsNone(snapshot["tool_selected"])
        np.testing.assert_array_equal(
            session.object_T,
            session.initial_object_T,
        )

    def test_live_pinch_grabs_and_moves_cube(self):
        session = ClaySession()
        hand = np.eye(4)
        hand[:3, 3] = session.object_T[:3, 3]
        observation = {
            "slot": 1,
            "hand_T": hand,
            "pinching": True,
            "pinch_point": hand[:3, 3],
        }
        session.update_cube([observation], .01)
        self.assertTrue(session.object_grabbed)

        hand = hand.copy()
        hand[:3, 3] += np.array([.06, -.08, 0.0])
        observation.update(hand_T=hand, pinch_point=hand[:3, 3])
        for _ in range(4):
            session.update_cube([observation], .04)
        self.assertTrue(session.object_grabbed)
        np.testing.assert_allclose(
            session.object_T[:3, 3],
            hand[:3, 3],
            atol=.002,
        )

    def test_default_main_launches_clay_workbench(self):
        with patch("workbench_app.launch", return_value=0) as launch, patch("main.build_source") as capture:
            self.assertEqual(main.main([]), 0)
            args = launch.call_args.args[0]
            self.assertEqual((args.scene, args.source), ("clay", "demo"))
            capture.assert_not_called()

    def test_no_ui_uses_same_clay_backend(self):
        with patch("clay_runtime.run_clay", return_value=0) as run:
            self.assertEqual(main.main(["--no-ui", "--source", "webcam"]), 0)
            self.assertEqual(run.call_args.args[0].source, "webcam")


if __name__ == "__main__":
    unittest.main()
