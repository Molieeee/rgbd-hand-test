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

    def test_wide_roller_is_horizontal_with_circular_profile_and_flat_ends(self):
        session = ClaySession()
        # 刀刃向上倾斜，滚筒依然水平且居中于刃口。
        root = np.array([-.020, -.015, 0.0])
        tip = -root
        for radius, length in ((.002, .0196), (.005, .049), (.010, .098)):
            with self.subTest(radius=radius):
                session.action({"type": "configure", "brush_radius_m": radius})
                self.assertAlmostEqual(session.snapshot()["roller_length_m"], length)
                cutter = session._blade_sweep_cutter(root, tip, root, tip)
                vertices = np.asarray(cutter.to_mesh64().vert_properties)
                np.testing.assert_allclose(np.abs(vertices[:, 0]), length / 2, atol=1e-9)
                np.testing.assert_allclose(np.linalg.norm(vertices[:, 1:], axis=1), radius)
                self.assertAlmostEqual(cutter.volume() / (np.pi * radius**2 * length),
                                       1.0, delta=.004)

    def test_wide_roller_contact_uses_radius_and_length_on_current_clay(self):
        session = ClaySession()
        z = -session.clay.radius
        root, tip = np.array([-.0245, 0.0, z]), np.array([.0245, 0.0, z])
        outside = np.array([0.0, 0.0, -.004])
        lateral = np.array([.050, 0.0, 0.0])
        session.action({"type": "configure", "brush_radius_m": .002})
        self.assertFalse(session.blade_touches_clay(root + outside, tip + outside))
        self.assertFalse(session.blade_touches_clay(root + lateral, tip + lateral))
        self.assertFalse(session.shave_line_at(root + outside, tip + outside,
                                              root + outside, tip + outside))
        self.assertEqual(session.clay.topology_version, 0)
        session.action({"type": "configure", "brush_radius_m": .005})
        self.assertTrue(session.blade_touches_clay(root + outside, tip + outside))
        self.assertTrue(session.blade_touches_clay(root + lateral, tip + lateral))
        self.assertFalse(session.blade_touches_clay(root, root))
        self.assertFalse(session.blade_touches_clay(root, tip[:2]))
        self.assertFalse(session.blade_touches_clay(root, [0, np.nan, 0]))
        self.assertTrue(session.shave_line_at(root, tip, root, tip))
        self.assertFalse(session.blade_touches_clay(root, tip))
        self.assertFalse(session.shave_line_at(root, tip, root, tip))
        self.assertEqual(session.snapshot()["boolean_cuts"], 1)
        self.assertEqual(session.clay.topology_version, 1)

    def test_wide_roller_sweeps_continuously_and_turns_with_the_blade(self):
        session = ClaySession()
        root = np.array([-.0245, 0.0, 0.0])
        tip = -root
        offset = np.array([0.0, .020, 0.0])
        static = session._blade_sweep_cutter(root, tip, root, tip)
        moving = session._blade_sweep_cutter(root, tip, root + offset, tip + offset)
        self.assertAlmostEqual(moving.volume() - static.volume(), .020 * .010 * .049,
                               delta=1e-10)
        turned = session._blade_sweep_cutter(root, tip, root[::-1], tip[::-1])
        self.assertGreater(turned.volume(), static.volume())
        self.assertAlmostEqual((static ^ turned).volume(), static.volume(), delta=1e-12)
        # 两帧分别在顶面和侧面之外，中间轨迹经过泥坯上沿。
        start = np.array([0.0, .10, -.055])
        end = np.array([0.0, .07, -.085])
        self.assertFalse(session.blade_touches_clay(root + start, tip + start))
        self.assertFalse(session.blade_touches_clay(root + end, tip + end))
        self.assertTrue(session.shave_line_at(root + start, tip + start,
                                             root + end, tip + end))

    def test_wide_demo_uses_brush_size_and_respects_pause(self):
        session = ClaySession()
        session.action({"type": "pause"})
        session.action({"type": "demo_shave"})
        self.assertEqual(session.clay.topology_version, 0)
        session.action({"type": "start"})
        for radius in (.002, .010):
            session.action({"type": "configure", "brush_radius_m": radius})
            session.action({"type": "demo_shave"})
            clay = session.clay.snapshot_manifold()
            # 从正面测量槽底和圆弧上的深度，不依赖三角网格的顶点分布。
            for y in (0.0, radius * .5):
                hits = clay.ray_cast((0.0, y, -.10), (0.0, y, 0.0))
                expected = -session.clay.radius + np.sqrt(radius**2 - y**2)
                self.assertAlmostEqual(hits[0].position[2], expected, delta=1e-6)

    def test_wide_blade_drops_detached_small_components(self):
        session = ClaySession()
        session.action({"type": "configure", "brush_radius_m": .010})
        # 两条相邻滚筒轨迹横贯泥坯，切掉顶部。
        for x in (-.035, .035):
            for z in (-.080, 0.0):
                root = np.array([x - .0245, .04, z])
                tip = np.array([x + .0245, .04, z])
                move = np.array([0.0, 0.0, .080])
                self.assertTrue(session.shave_line_at(root, tip, root + move, tip + move))

        parts = session.clay.snapshot_manifold().decompose()
        self.assertEqual(len(parts), 1)
        self.assertGreater(float(parts[0].volume()), 0.0)
        self.assertAlmostEqual(parts[0].bounding_box()[4], .030, delta=1e-6)

    def test_parameters_are_clamped_and_invalid_values_rejected(self):
        session = ClaySession()
        session.action({"type": "configure", "brush_radius_m": 1, "demo_depth_m": -1})
        self.assertEqual(session.radius_m, .01)
        self.assertEqual(session.depth_m, .001)
        with self.assertRaises(ValueError):
            session.action({"type": "configure", "brush_radius_m": float("nan")})
        self.assertEqual(session.radius_m, .01)

    def test_clay_workbench_only_exposes_knives(self):
        session = ClaySession()
        session.action({"type": "configure", "grab_radius_m": .06})
        session.action({"type": "tool_hover", "tool": "knife"})
        session.action({"type": "tool_select", "tool": "knife"})
        snapshot = session.snapshot()
        self.assertEqual(snapshot["grab_radius_m"], .06)
        self.assertEqual(snapshot["tool_hovered"], "knife")
        self.assertEqual(snapshot["tool_selected"], "knife")
        self.assertEqual(snapshot["tool_shelf"], [
            {"name": "knife", "label": "刻刀"},
            {"name": "wide_knife", "label": "宽刃刻刀"},
        ])
        self.assertNotIn("object", snapshot)
        self.assertNotIn("object_pinch_distance_m", snapshot)
        session.action({"type": "reset"})
        self.assertIsNone(session.snapshot()["tool_selected"])
        self.assertIsNone(session.snapshot()["tool_hovered"])

    def test_clay_scene_disables_box_and_cube_shortcut(self):
        from clay_runtime import run_clay
        args = main.parse_args(["--source", "demo"])
        with patch("clay_runtime.Scene") as scene:
            run_clay(args, should_stop=lambda: True)
            self.assertIs(scene.call_args.kwargs["show_box"], False)
            self.assertTrue(scene.call_args.kwargs["show_tool_rack"])
            scene.return_value.update_object.assert_not_called()
            keys = {call.args[0] for call in scene.return_value.vis.register_key_callback.call_args_list}
            self.assertNotIn(ord("C"), keys)
            self.assertTrue({ord("T"), ord("Y"), ord("G")} <= keys)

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

    def test_large_clay_rotation_keeps_boolean_stroke_continuous(self):
        session = ClaySession()
        pose = session.clay.pose_scene
        tip_scene = (
            pose[:3, :3] @ np.array([0.0, 0.0, -session.clay.radius])
            + pose[:3, 3]
        )
        for _ in range(4):
            session.action({"type": "turn", "angle": 0.6})
            pose = session.clay.pose_scene
            tip_local = pose[:3, :3].T @ (tip_scene - pose[:3, 3])
            direction = pose[:3, :3].T @ np.array([0.0, 0.0, 1.0])
            self.assertTrue(session.carve_at(
                tip_local, direction, radius=0.005, depth=0.002
            ))
        self.assertEqual(session._boolean_cut_count, 4)


if __name__ == "__main__":
    unittest.main()
