"""布尔切削版桌面原型：球/胶囊/盒子和泥坯直接求差。

    python tool_demo_bool.py
    python tool_demo_bool.py --verify-dir D:/tmp/tool_bool_verify

和 ``tool_demo.py`` 共用工具架、相机和光标拾取，但切削不再移动原有顶点，
而是用 ``trimesh + manifold3d`` 做真正的布尔差：

* 刻刀 / 细节笔刀：球/胶囊沿光标轨迹扫过，直接挖掉；
* 削刀：平底盒子沿光标轨迹扫过，挖出平底槽；
* 切削后如果分成多个连通分量，只保留体积最大的主体。

因此不会出现固定拓扑位移造成的拉伸三角片、顶面圆心放射纹和交界处台阶，
细节也不再受原始网格间距限制。
"""
from __future__ import annotations

import argparse
import math
import time
import types
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

from render import BooleanClay, Scene
from render.tool_rack_proto import ToolRack
from tool_demo_proto import (
    MouseProbe,
    local_pick,
    ray_mesh_hit,
    verify,
)

TOOL_CONFIG = {
    "knife": {
        "label": "刻刀",
        "kind": "sphere",
        "radius": 0.0060,
        "max_stroke": 0.008,
    },
    # 削刀暂时注释掉，保留配置以便以后恢复。
    # "rough": {
    #     "label": "削刀",
    #     "kind": "flat",
    #     "radius": 0.0100,
    #     "thickness": 0.0050,
    # },
    "detail": {
        "label": "细节笔刀",
        "kind": "sphere",
        "radius": 0.0020,
        "max_stroke": 0.008,
    },
}


def _sphere(center, radius, subdivisions=3):
    mesh = trimesh.creation.icosphere(
        subdivisions=subdivisions, radius=float(radius)
    )
    mesh.apply_translation(np.asarray(center, dtype=np.float64))
    return mesh


def _capsule(start, end, radius):
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    delta = end - start
    length = float(np.linalg.norm(delta))
    if length < 1e-7:
        return _sphere(start, radius)
    capsule = trimesh.creation.capsule(
        height=length, radius=float(radius), count=[16, 16]
    )
    rotation = trimesh.geometry.align_vectors(
        [0.0, 0.0, 1.0], delta / length
    )
    capsule.apply_transform(rotation)
    capsule.apply_translation((start + end) / 2.0)
    return capsule


def _flat_box(start, end, normal, radius, thickness, margin=0.02):
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    delta = end - start
    delta = delta - float(delta @ normal) * normal
    length = float(np.linalg.norm(delta))
    if length > 1e-9:
        direction = delta / length
    else:
        direction = np.cross(normal, np.array([0.0, 1.0, 0.0]))
        if np.linalg.norm(direction) < 1e-9:
            direction = np.cross(normal, np.array([1.0, 0.0, 0.0]))
        direction /= np.linalg.norm(direction)
    side = np.cross(direction, normal)
    side /= np.linalg.norm(side)
    half_width = float(radius)
    box_length = length + 2.0 * half_width
    box_depth = float(thickness) + float(margin)
    box = trimesh.creation.box(
        extents=(box_length, box_depth, 2.0 * half_width)
    )
    transform = np.eye(4)
    transform[:3, 0] = direction
    transform[:3, 1] = normal
    transform[:3, 2] = side
    transform[:3, 3] = (
        (start + end) / 2.0
        + normal * ((float(margin) - float(thickness)) / 2.0)
    )
    box.apply_transform(transform)
    return box


def make_cutter(kind, start, end, normal, radius, thickness):
    if kind == "flat":
        return _flat_box(start, end, normal, radius, thickness)
    return _capsule(start, end, radius)


def main() -> None:
    parser = argparse.ArgumentParser(description="Boolean clay tool demo")
    parser.add_argument("--view", choices=["first", "camera"], default="first")
    parser.add_argument("--verify-dir", type=Path)
    parser.add_argument("--no-mouse", action="store_true",
                        help="disable the Windows cursor probe")
    parser.add_argument("--brush-radius", type=float, default=None)
    parser.add_argument("--shave-depth", type=float, default=None)
    parser.add_argument("--cap-segments", type=int, default=24)
    parser.add_argument("--radial-segments", type=int, default=144)
    parser.add_argument("--height-segments", type=int, default=72)
    args = parser.parse_args()

    # 削刀暂时停用，相关参数保留但不再生效。
    # if args.shave_depth is not None:
    #     TOOL_CONFIG["rough"]["thickness"] = float(
    #         np.clip(args.shave_depth, 0.0005, 0.012)
    #     )
    if args.brush_radius is not None:
        radius = float(np.clip(args.brush_radius, 0.002, 0.020))
        TOOL_CONFIG["knife"]["radius"] = radius

    clay = BooleanClay(
        radius=0.075,
        height=0.18,
        radial_segments=args.radial_segments,
        height_segments=args.height_segments,
        cap_segments=args.cap_segments,
    )
    pose = np.eye(4)
    pose[:3, 3] = [0.0, -0.18 + clay.height / 2.0, -0.50]
    clay.set_pose(pose)
    scene = Scene(
        window_name="Boolean clay | 1 knife 3 detail | Q quit",
        clay=clay,
        focus_distance=0.50,
        look_at_y=0.15,
        first_person=args.view == "first",
        show_tool_rack=False,
    )
    rack = ToolRack(
        scene.vis,
        table_top=0.18,
        table_center_z=0.55,
        mat_offset_z=0.08,
    )
    rack.add()

    brush = {
        "tool_name": "knife",
        "kind": TOOL_CONFIG["knife"]["kind"],
        "radius": float(
            np.clip(
                args.brush_radius
                if args.brush_radius is not None
                else TOOL_CONFIG["knife"]["radius"],
                0.002,
                0.020,
            )
        ),
        "thickness": 0.0050,
    }
    stroke = {
        "down": False,
        "last_hit": None,
        "last_normal": None,
        "last_ray_dir": None,
        "base_manifold": None,
        "base_scene": None,
        "cutter_manifold": None,
        "locked_camera": None,
        "radius": 0.0,
        "thickness": 0.0,
        "kind": "sphere",
    }

    try:
        if args.verify_dir:
            verify(scene, rack, args.verify_dir)
            return

        print(
            "mouse: click tool to take; hold left on clay to cut; "
            "right-click release\n"
            "keys: 1 knife | 3 detail | 0 release | "
            "[ ] cutter radius | R reset | Q quit"
        )
        positions = rack.tool_positions()
        pointer = o3d.geometry.TriangleMesh.create_sphere(0.0055, resolution=12)
        pointer.paint_uniform_color([0.20, 0.90, 0.45])
        pointer.compute_vertex_normals()
        pointer_added = False
        probe = None if args.no_mouse else MouseProbe(
            scene, rack.top_y + 0.022, scene.vis.get_window_name()
        )

        def show_pointer(point, lift=0.006):
            nonlocal pointer_added
            if point is None:
                if pointer_added:
                    scene.vis.remove_geometry(
                        pointer, reset_bounding_box=False
                    )
                    pointer_added = False
                return
            radius = float(brush["radius"])
            current_radius = 0.0055
            # resize only if the brush radius changed
            if pointer_added:
                vertices = np.asarray(pointer.vertices)
                current_radius = float(
                    np.linalg.norm(vertices - vertices.mean(axis=0), axis=1).max()
                )
            if abs(radius - current_radius) > 1e-9:
                pointer.scale(
                    radius / max(current_radius, 1e-9),
                    center=pointer.get_center(),
                )
            target = np.asarray(
                [point[0], point[1] + lift, point[2]], dtype=np.float64
            )
            if not pointer_added:
                scene.vis.add_geometry(pointer, reset_bounding_box=False)
                pointer.translate(target, relative=True)
                pointer_added = True
            else:
                pointer.translate(target - np.asarray(pointer.get_center()))
            scene.vis.update_geometry(pointer)

        def use_tool(name):
            config = TOOL_CONFIG[name]
            rack.select(name)
            brush["tool_name"] = name
            brush["kind"] = config["kind"]
            brush["radius"] = float(
                np.clip(config["radius"], 0.002, 0.020)
            )
            brush["thickness"] = float(
                config.get("thickness", brush["thickness"])
            )
            print(
                f"selected: {name} ({config['label']}) "
                f"radius {brush['radius'] * 1000:.1f} mm"
            )

        def stop_stroke():
            stroke["down"] = False
            stroke["last_hit"] = None
            stroke["last_normal"] = None
            stroke["last_ray_dir"] = None
            stroke["base_manifold"] = None
            stroke["base_scene"] = None
            stroke["cutter_manifold"] = None
            stroke["locked_camera"] = None

        def accumulate_cutter(cutter):
            """把这一段刀具并入本笔的刀具并集，再从笔画起点快照重算。

            一笔之内无论来回削多少次，结果始终是 base - 并集，不会因为
            命中点被压低而每帧再挖深一层。
            """
            cutter_manifold = BooleanClay.cutter_manifold(cutter)
            if cutter_manifold is None:
                return False
            current = stroke["cutter_manifold"]
            try:
                stroke["cutter_manifold"] = (
                    cutter_manifold
                    if current is None
                    else current + cutter_manifold
                )
            except Exception as exc:
                if not stroke.get("skip_reported", False):
                    print(f"cutter union skipped: {exc}")
                    stroke["skip_reported"] = True
                return False
            base = stroke["base_manifold"]
            if base is None:
                return False
            if clay.apply_union_cut(base, stroke["cutter_manifold"]):
                scene.update_clay()
                return True
            if not stroke.get("skip_reported", False):
                print("cut skipped: boolean union failed")
                stroke["skip_reported"] = True
            return False

        def apply_cut(start, end, normal):
            return accumulate_cutter(
                make_cutter(
                    stroke["kind"],
                    start,
                    end,
                    normal,
                    stroke["radius"],
                    stroke["thickness"],
                )
            )

        def apply_sphere_dot(center):
            radius = min(float(stroke["radius"]), 0.003)
            return accumulate_cutter(_sphere(center, radius))

        def pick_callback(name):
            def callback(vis):
                use_tool(name)
                return False
            return callback

        def release_callback(vis):
            stop_stroke()
            rack.end_hold()
            rack.release()
            print("selected: None")
            return False

        def hover_callback(name):
            def callback(vis):
                print(f"hover: {rack.set_pointer(positions[name])}")
                return False
            return callback

        def clear_hover_callback(vis):
            rack.set_pointer(None)
            return False

        def reset_callback(vis):
            stop_stroke()
            rack.end_hold()
            scene.reset_clay()
            rack.reset()
            print("reset")
            return False

        def radius_callback(delta):
            def callback(vis):
                brush["radius"] = float(
                    np.clip(brush["radius"] + delta, 0.002, 0.020)
                )
                TOOL_CONFIG[brush["tool_name"]]["radius"] = brush["radius"]
                print(
                    f"{TOOL_CONFIG[brush['tool_name']]['label']} radius: "
                    f"{brush['radius'] * 1000:.1f} mm"
                )
                return False
            return callback

        def depth_callback(delta):
            def callback(vis):
                config = TOOL_CONFIG[brush["tool_name"]]
                if "thickness" not in config:
                    print("this tool has no shave depth; use [ ] radius")
                    return False
                depth = float(
                    np.clip(config["thickness"] + delta, 0.0005, 0.012)
                )
                config["thickness"] = depth
                brush["thickness"] = depth
                print(f"shave depth: {depth * 1000:.1f} mm")
                return False
            return callback

        def turn_callback(angle):
            def callback(vis):
                current = clay.pose_scene
                current[:3, :3] = (
                    o3d.geometry.get_rotation_matrix_from_xyz((0, angle, 0))
                    @ current[:3, :3]
                )
                scene.update_clay(pose_scene=current)
                return False
            return callback

        def view_callback(vis):
            scene._frame_view()
            return False

        def quit_callback(vis):
            vis.close()
            return False

        scene.vis.register_key_callback(ord("1"), pick_callback("knife"))
        # scene.vis.register_key_callback(ord("2"), pick_callback("rough"))
        scene.vis.register_key_callback(ord("3"), pick_callback("detail"))
        scene.vis.register_key_callback(ord("0"), release_callback)
        scene.vis.register_key_callback(ord("H"), hover_callback("knife"))
        # scene.vis.register_key_callback(ord("J"), hover_callback("rough"))
        scene.vis.register_key_callback(ord("I"), hover_callback("detail"))
        scene.vis.register_key_callback(ord("K"), clear_hover_callback)
        scene.vis.register_key_callback(ord("R"), reset_callback)
        scene.vis.register_key_callback(ord("["), radius_callback(-0.0005))
        scene.vis.register_key_callback(ord("]"), radius_callback(0.0005))
        scene.vis.register_key_callback(ord(","), depth_callback(-0.0005))
        scene.vis.register_key_callback(ord("."), depth_callback(0.0005))
        scene.vis.register_key_callback(ord("A"), turn_callback(-0.15))
        scene.vis.register_key_callback(ord("F"), turn_callback(0.15))
        scene.vis.register_key_callback(ord("V"), view_callback)
        scene.vis.register_key_callback(ord("Q"), quit_callback)

        while scene.render():
            if stroke["down"] and stroke["locked_camera"] is not None:
                scene.vis.get_view_control().convert_from_pinhole_camera_parameters(
                    stroke["locked_camera"], True
                )
            if probe is None:
                time.sleep(0.005)
                continue
            point, _inside, clicked, left_pressed, left_released, right_pressed = (
                probe.update()
            )
            hit = ray_mesh_hit(scene, probe.last_ray)
            if hit is not None:
                distance, hit_point, hit_normal = hit
            else:
                distance, hit_point, hit_normal = (
                    None, point, np.array([0.0, 1.0, 0.0])
                )
            cursor_point = hit_point if hit_point is not None else point
            show_pointer(cursor_point)

            if rack.selected is None:
                rack.set_pointer(point)
            else:
                rack.set_pointer(None)
                if rack.held != rack.selected:
                    rack.begin_hold(rack.selected)
                if cursor_point is not None:
                    rack.set_held_pose(cursor_point, hit_normal)

            if clicked and rack.selected is None:
                name = rack.pick(point)
                if name is not None:
                    use_tool(name)
                    rack.begin_hold(name)
                    if cursor_point is not None:
                        rack.set_held_pose(cursor_point, hit_normal)
                    print(f"selected: {name}")

            if left_released:
                stop_stroke()
            if right_pressed and rack.selected:
                stop_stroke()
                rack.end_hold()
                rack.release()
                print("selected: None")

            if left_pressed and rack.selected is None:
                print("press: no tool selected")
            if left_pressed and rack.selected and hit is None:
                print("press: ray missed clay")

            if left_pressed and rack.selected and hit is not None:
                start_pick = local_pick(
                    clay, hit_point, hit_normal, distance
                )
                stroke["down"] = True
                stroke["last_hit"] = start_pick.point_local.copy()
                stroke["last_normal"] = start_pick.normal_local.copy()
                stroke["last_ray_dir"] = np.asarray(
                    probe.last_ray[1], dtype=np.float64
                ).copy()
                stroke["radius"] = float(brush["radius"])
                stroke["thickness"] = float(brush["thickness"])
                stroke["kind"] = brush["kind"]
                stroke["skip_reported"] = False
                stroke["base_manifold"] = clay.snapshot_manifold()
                stroke["base_scene"] = types.SimpleNamespace(
                    clay_visual=clay.mesh_scene()
                )
                stroke["cutter_manifold"] = None
                stroke["locked_camera"] = (
                    scene.vis.get_view_control()
                    .convert_to_pinhole_camera_parameters()
                )
                # 平底刀按下时用小球点一下，避免点击毫无反馈；
                # 真正的大面积平底切削仍然由拖动时的盒子完成。
                if stroke["kind"] == "flat":
                    apply_sphere_dot(start_pick.point_local)
                else:
                    apply_cut(
                        start_pick.point_local,
                        start_pick.point_local,
                        start_pick.normal_local,
                    )
                print("stroke start")

            if (
                stroke["down"]
                and probe.left_down
                and hit is not None
                and stroke["last_hit"] is not None
            ):
                # 用鼠标射线方向的变化判断“有没有动”，而不是用会被
                # 切削改动的曲面交点；这样停手不会因命中点后退而继续钻。
                current_dir = np.asarray(
                    probe.last_ray[1], dtype=np.float64
                )
                if stroke["last_ray_dir"] is None:
                    stroke["last_ray_dir"] = current_dir.copy()
                    time.sleep(0.003)
                    continue
                previous_dir = stroke["last_ray_dir"]
                cosine = float(
                    np.clip(current_dir @ previous_dir, -1.0, 1.0)
                )
                angle = math.acos(cosine)
                if angle < 0.0006:
                    time.sleep(0.003)
                    continue

                # 两帧之间光标可能跳得比较远。直接连接前后两个命中点会
                # 在圆柱内部拉出一条弦，布尔差就会“从左横穿到右”。
                # 这里在两条射线之间插值若干条射线，逐段求交并切削，
                # 让刀路真正贴着曲面走。
                steps = int(np.clip(math.ceil(angle / 0.0015), 1, 6))
                ray_origin = np.asarray(
                    probe.last_ray[0], dtype=np.float64
                )
                for step in range(1, steps + 1):
                    t = step / steps
                    direction = (1.0 - t) * previous_dir + t * current_dir
                    length = float(np.linalg.norm(direction))
                    if length < 1e-12:
                        continue
                    direction /= length
                    step_hit = ray_mesh_hit(
                        stroke["base_scene"], (ray_origin, direction)
                    )
                    if step_hit is None:
                        break
                    step_distance, step_point, step_normal = step_hit
                    step_pick = local_pick(
                        clay, step_point, step_normal, step_distance
                    )
                    apply_cut(
                        stroke["last_hit"],
                        step_pick.point_local,
                        step_pick.normal_local,
                    )
                    stroke["last_hit"] = step_pick.point_local.copy()
                    stroke["last_normal"] = step_pick.normal_local.copy()
                stroke["last_ray_dir"] = current_dir.copy()
            time.sleep(0.003)
    finally:
        scene.close()


if __name__ == "__main__":
    main()
