"""桌面工具架原型：刻刀的放置、悬停高亮和选取。

    python tool_demo.py
    python tool_demo.py --verify-dir D:/tmp/tool_verify

这是本地原型，不接摄像头、不修改 main.py。E 接入手部后，把捏合点转到
场景坐标，调用 ToolRack.pick() / set_pointer() / select() 即可复用。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import open3d as o3d

from interaction.sculpt import (
    BrushCommand,
    PickResult,
    StrokeSampler,
    Topology,
    apply_brush,
)
from render import ClayMesh, Scene
from render.tool_rack import ToolRack


def ray_mesh_hit(scene: Scene, ray):
    """返回 (命中距离, 场景坐标交点, 朝外法线)；Möller–Trumbore，向量化。"""
    if ray is None or scene.clay_visual is None:
        return None
    origin, direction = ray
    vertices = np.asarray(scene.clay_visual.vertices, dtype=np.float64)
    triangles = np.asarray(scene.clay_visual.triangles, dtype=np.int64)
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    pvec = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, pvec)
    valid = np.abs(det) > 1e-12
    if not np.any(valid):
        return None
    inv_det = np.zeros_like(det)
    inv_det[valid] = 1.0 / det[valid]
    tvec = origin - v0
    u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    qvec = np.cross(tvec, e1)
    v = np.einsum("ij,j->i", qvec, direction) * inv_det
    t = np.einsum("ij,ij->i", e2, qvec) * inv_det
    valid &= (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9) & (t > 1e-6)
    if not np.any(valid):
        return None
    index = int(np.argmin(np.where(valid, t, np.inf)))
    distance = float(t[index])
    point = origin + distance * direction
    normal = np.cross(e1[index], e2[index])
    normal /= np.linalg.norm(normal)
    if float(normal @ direction) > 0.0:
        normal = -normal
    return distance, point, normal


def local_pick(clay: ClayMesh, point_scene, normal_scene, distance: float):
    pose = clay.pose_scene
    rotation = pose[:3, :3]
    translation = pose[:3, 3]
    point_local = rotation.T @ (np.asarray(point_scene) - translation)
    normal_local = rotation.T @ np.asarray(normal_scene)
    normal_local /= np.linalg.norm(normal_local)
    return PickResult(
        True, 0, point_local, normal_local, float(distance), clay.version
    )


class MouseProbe:
    """把 Windows 光标位置反投影到桌面平面，并检测左键点击。"""

    def __init__(self, scene: Scene, plane_y: float, title: str):
        self.scene = scene
        self.plane_y = float(plane_y)
        self.user32 = None
        self.hwnd = None
        self._was_left = False
        self._was_right = False
        self._press_xy: tuple[int, int] | None = None
        self.last_ray = None
        self.left_down = False
        if sys.platform != "win32":
            return
        import ctypes
        from ctypes import wintypes

        self.ctypes = ctypes
        self.wintypes = wintypes
        user32 = ctypes.windll.user32
        user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        user32.FindWindowW.restype = wintypes.HWND
        user32.GetClientRect.argtypes = [
            wintypes.HWND, ctypes.POINTER(wintypes.RECT)
        ]
        user32.GetClientRect.restype = wintypes.BOOL
        user32.ClientToScreen.argtypes = [
            wintypes.HWND, ctypes.POINTER(wintypes.POINT)
        ]
        user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user32.GetAsyncKeyState.restype = ctypes.c_short
        self.user32 = user32
        self.hwnd = user32.FindWindowW(None, title)
        if not self.hwnd:
            print("warning: Open3D window not found; mouse control disabled")

    def _ray(self, x: int, y: int, width: int, height: int):
        if width <= 0 or height <= 0:
            return None
        params = self.scene.vis.get_view_control().convert_to_pinhole_camera_parameters()
        intrinsic = params.intrinsic
        if intrinsic.width <= 0 or intrinsic.height <= 0:
            return None
        matrix = np.asarray(intrinsic.intrinsic_matrix, dtype=np.float64)
        fx, fy = matrix[0, 0], matrix[1, 1]
        cx, cy = matrix[0, 2], matrix[1, 2]
        if abs(fx) < 1e-9 or abs(fy) < 1e-9:
            return None
        px = float(x) / width * intrinsic.width
        py = float(y) / height * intrinsic.height
        direction_camera = np.array(
            [(px - cx) / fx, (py - cy) / fy, 1.0], dtype=np.float64
        )
        extrinsic = np.asarray(params.extrinsic, dtype=np.float64)
        rotation = extrinsic[:3, :3]
        translation = extrinsic[:3, 3]
        center = -rotation.T @ translation
        direction = rotation.T @ direction_camera
        direction /= np.linalg.norm(direction)
        return center, direction

    def _plane_hit(self, ray):
        if ray is None:
            return None
        center, direction = ray
        if abs(direction[1]) < 1e-8:
            return None
        scale = (self.plane_y - center[1]) / direction[1]
        if scale <= 0:
            return None
        return center + scale * direction

    def update(self):
        """返回 (桌面交点, 是否在窗口内, 点击, 按下, 松开, 右键按下)。"""
        if self.user32 is None or not self.hwnd:
            return None, False, False, False, False, False
        ctypes = self.ctypes
        wintypes = self.wintypes
        rect = wintypes.RECT()
        if not self.user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
            return None, False, False, False, False, False
        origin = wintypes.POINT(0, 0)
        self.user32.ClientToScreen(self.hwnd, ctypes.byref(origin))
        cursor = wintypes.POINT()
        self.user32.GetCursorPos(ctypes.byref(cursor))
        x = cursor.x - origin.x
        y = cursor.y - origin.y
        inside = 0 <= x < rect.right and 0 <= y < rect.bottom
        left = bool(self.user32.GetAsyncKeyState(0x01) & 0x8000)
        right = bool(self.user32.GetAsyncKeyState(0x02) & 0x8000)
        clicked = left_pressed = left_released = right_pressed = False
        if left and not self._was_left:
            self._press_xy = (x, y)
            left_pressed = inside
        if not left and self._was_left:
            if self._press_xy is not None:
                dx = abs(x - self._press_xy[0])
                dy = abs(y - self._press_xy[1])
                clicked = inside and dx + dy <= 8
            self._press_xy = None
            left_released = True
        if right and not self._was_right:
            right_pressed = inside
        self._was_left, self._was_right = left, right
        self.left_down = left
        self.last_ray = self._ray(x, y, rect.right, rect.bottom) if inside else None
        point = self._plane_hit(self.last_ray)
        return point, inside, clicked, left_pressed, left_released, right_pressed


def _capture(scene: Scene, output: Path, name: str) -> None:
    for _ in range(8):
        if not scene.render():
            raise RuntimeError("Window closed during verification")
    scene.vis.capture_screen_image(str(output / f"{name}.png"), do_render=True)


def verify(scene: Scene, rack: ToolRack, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    positions = rack.tool_positions()
    report = {
        "tools": sorted(rack.tools),
        "grab_points_scene": {k: v.tolist() for k, v in positions.items()},
        "pick_radius_m": 0.080,
    }
    _capture(scene, output, "01-tools")

    knife_point = positions["knife"]
    hover = rack.set_pointer(knife_point)
    report["hover_knife"] = hover
    _capture(scene, output, "02-hover-knife")

    report["selected_knife"] = rack.select("knife")
    _capture(scene, output, "03-knife-selected")

    rack.set_pointer(None)
    rack.release()
    report["released"] = rack.selected is None
    _capture(scene, output, "04-released")
    (output / "tools.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Clay tool rack prototype")
    parser.add_argument("--view", choices=["first", "camera"], default="first")
    parser.add_argument("--verify-dir", type=Path)
    parser.add_argument("--no-mouse", action="store_true",
                        help="disable the Windows cursor probe")
    parser.add_argument("--brush-radius", type=float, default=0.004,
                        help="carving brush radius in metres (default 4 mm)")
    parser.add_argument("--brush-strength", type=float, default=0.8,
                        help="carving strength in [0, 1]")
    parser.add_argument("--radial-segments", type=int, default=144)
    parser.add_argument("--height-segments", type=int, default=72)
    args = parser.parse_args()

    clay = ClayMesh(
        radial_segments=args.radial_segments,
        height_segments=args.height_segments,
    )
    pose = np.eye(4)
    pose[:3, 3] = [0.0, -0.18 + clay.height / 2.0, -0.50]
    clay.set_pose(pose)
    scene = Scene(
        window_name="Tool rack | click take | hold left on clay to carve | right-click release | Q quit",
        clay=clay,
        focus_distance=0.50,
        look_at_y=0.15,
        first_person=args.view == "first",
    )
    rack = ToolRack(
        scene.vis,
        table_top=0.18,
        table_center_z=0.55,
        mat_offset_z=0.08,
    )
    rack.add()
    topology = Topology(clay.vertices_local, clay.triangles)
    brush = {
        "tool": "carve",
        "radius": float(np.clip(args.brush_radius, 0.003, 0.020)),
        "strength": float(np.clip(args.brush_strength, 0.05, 1.0)),
        "down": False,
        "stroke_id": 0,
        "stroke_start": None,
        "last": time.perf_counter(),
        "locked_camera": None,
        "sampler": StrokeSampler(
            spacing_factor=0.25, min_spacing_m=0.0008, max_stamps_per_step=128
        ),
        "max_step": 0.0015,
        "max_stroke": 0.005,
        "speed": 0.04,          # 虚拟刻刀沿表面移动的速度，用于把间距换成深度
        "min_move": 0.0004,     # 小于 0.4 mm 视为原地停留，不继续挖坑
        "last_point": None,
    }

    try:
        if args.verify_dir:
            verify(scene, rack, args.verify_dir)
            return

        print(
            "mouse: move to hover; click knife to take; hold left over clay to carve; "
            "right-click release\n"
            "keys: 1 take | 0 release | S carve/smooth | [ ] brush radius | R reset | "
            "A/F turn clay | V view | Q quit"
        )

        positions = rack.tool_positions()
        pointer = o3d.geometry.TriangleMesh.create_sphere(0.0055, resolution=12)
        pointer.paint_uniform_color([0.20, 0.90, 0.45])
        pointer.compute_vertex_normals()
        pointer_added = False
        probe = None if args.no_mouse else MouseProbe(
            scene, rack.top_y + 0.022, scene.vis.get_window_name()
        )

        def show_pointer(point) -> None:
            nonlocal pointer_added
            if point is None:
                if pointer_added:
                    scene.vis.remove_geometry(pointer, reset_bounding_box=False)
                    pointer_added = False
                return
            target = np.array(
                [point[0], point[1] + 0.006, point[2]], dtype=np.float64
            )
            if not pointer_added:
                scene.vis.add_geometry(pointer, reset_bounding_box=False)
                pointer.translate(target, relative=True)
                pointer_added = True
            else:
                pointer.translate(target - np.asarray(pointer.get_center()))
            scene.vis.update_geometry(pointer)

        def pick_callback(name: str):
            def callback(vis) -> bool:
                if rack.selected and rack.selected != name:
                    rack.end_hold()
                rack.select(name)
                print(f"selected: {rack.selected}")
                return False
            return callback

        def stop_brush() -> None:
            brush["down"] = False
            brush["stroke_start"] = None
            brush["locked_camera"] = None
            brush["last_point"] = None
            brush["sampler"].end()

        def release_callback(vis) -> bool:
            stop_brush()
            rack.end_hold()
            rack.release()
            print("selected: None")
            return False

        def hover_callback(name: str):
            def callback(vis) -> bool:
                hover = rack.set_pointer(positions[name])
                print(f"hover: {hover}")
                return False
            return callback

        def clear_hover_callback(vis) -> bool:
            rack.set_pointer(None)
            print("hover: None")
            return False

        def reset_callback(vis) -> bool:
            stop_brush()
            rack.end_hold()
            scene.reset_clay()
            rack.reset()
            print("reset")
            return False

        def tool_callback(vis) -> bool:
            brush["tool"] = "smooth" if brush["tool"] == "carve" else "carve"
            print(f"brush tool: {brush['tool']}")
            return False

        def radius_callback(delta: float):
            def callback(vis) -> bool:
                brush["radius"] = float(
                    np.clip(brush["radius"] + delta, 0.003, 0.020)
                )
                print(f"brush radius: {brush['radius'] * 1000:.1f} mm")
                return False
            return callback

        def turn_callback(angle: float):
            def callback(vis) -> bool:
                current = clay.pose_scene
                current[:3, :3] = (
                    o3d.geometry.get_rotation_matrix_from_xyz((0, angle, 0))
                    @ current[:3, :3]
                )
                scene.update_clay(pose_scene=current)
                return False
            return callback

        def view_callback(vis) -> bool:
            scene._frame_view()
            return False

        def quit_callback(vis) -> bool:
            vis.close()
            return False

        scene.vis.register_key_callback(ord("1"), pick_callback("knife"))
        scene.vis.register_key_callback(ord("0"), release_callback)
        scene.vis.register_key_callback(ord("H"), hover_callback("knife"))
        scene.vis.register_key_callback(ord("K"), clear_hover_callback)
        scene.vis.register_key_callback(ord("R"), reset_callback)
        scene.vis.register_key_callback(ord("S"), tool_callback)
        scene.vis.register_key_callback(ord("["), radius_callback(-0.004))
        scene.vis.register_key_callback(ord("]"), radius_callback(0.004))
        scene.vis.register_key_callback(ord("A"), turn_callback(-0.15))
        scene.vis.register_key_callback(ord("F"), turn_callback(0.15))
        scene.vis.register_key_callback(ord("V"), view_callback)
        scene.vis.register_key_callback(ord("Q"), quit_callback)
        while scene.render():
            if brush["down"] and brush["locked_camera"] is not None:
                # 雕刻时冻结视角，避免左键拖动同时旋转相机。
                scene.vis.get_view_control().convert_from_pinhole_camera_parameters(
                    brush["locked_camera"], True
                )
            if probe is not None:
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
                        rack.select(name)
                        rack.begin_hold(name)
                        if cursor_point is not None:
                            rack.set_held_pose(cursor_point, hit_normal)
                        print(f"selected: {name}")

                if left_released:
                    if brush["down"]:
                        total = float(
                            np.linalg.norm(
                                clay.vertices_local - brush["stroke_start"], axis=1
                            ).max()
                        )
                        print(f"stroke end: max depth {total * 1000:.2f} mm")
                    stop_brush()
                if right_pressed and rack.selected:
                    stop_brush()
                    rack.end_hold()
                    rack.release()
                    print("selected: None")

                if left_pressed and rack.selected and hit is not None:
                    brush["down"] = True
                    brush["stroke_id"] += 1
                    brush["stroke_start"] = clay.vertices_local.copy()
                    brush["last"] = time.perf_counter()
                    brush["frames"] = 0
                    start_pick = local_pick(clay, hit_point, hit_normal, distance)
                    brush["sampler"].begin(
                        clay.vertices_local,
                        start_pick.point_local,
                        start_pick.normal_local,
                        brush["stroke_id"],
                    )
                    brush["last_point"] = start_pick.point_local.copy()
                    brush["locked_camera"] = (
                        scene.vis.get_view_control()
                        .convert_to_pinhole_camera_parameters()
                    )
                    print(
                        f"stroke {brush['stroke_id']} start at "
                        f"{np.round(hit_point, 3).tolist()}"
                    )

                if brush["down"] and probe.left_down and hit is not None:
                    now = time.perf_counter()
                    frame_dt = float(np.clip(now - brush["last"], 1e-3, 0.05))
                    brush["last"] = now
                    pick = local_pick(clay, hit_point, hit_normal, distance)
                    move = (
                        float("inf")
                        if brush["last_point"] is None
                        else float(
                            np.linalg.norm(pick.point_local - brush["last_point"])
                        )
                    )
                    if move < brush["min_move"]:
                        time.sleep(0.005)
                        continue
                    stamps = brush["sampler"].step(
                        pick.point_local, pick.normal_local, brush["radius"]
                    )
                    brush["last_point"] = pick.point_local.copy()
                    if not stamps:
                        print("stroke ended: invalid hit or jump")
                        stop_brush()
                    else:
                        spacing = max(0.0008, brush["radius"] * 0.25)
                        if brush["tool"] == "smooth":
                            dt_each = max(frame_dt / len(stamps), 1e-5)
                        else:
                            dt_each = max(spacing / brush["speed"], 1e-5)
                        for stamp in stamps:
                            stamp_pick = PickResult(
                                True,
                                0,
                                stamp.point_local,
                                stamp.normal_local,
                                0.0,
                                clay.version,
                            )
                            command = BrushCommand(
                                brush["tool"],
                                brush["radius"],
                                brush["strength"],
                                dt_each,
                                brush["stroke_id"],
                            )
                            result = apply_brush(
                                clay.vertices_local,
                                stamp_pick,
                                command,
                                topology,
                                stroke_start=brush["stroke_start"],
                                max_step_depth_m=brush["max_step"],
                                max_stroke_depth_m=brush["max_stroke"],
                            )
                            if result.applied:
                                scene.update_clay(result.vertices)
                                brush["frames"] = brush.get("frames", 0) + 1
                                if brush["frames"] == 1:
                                    print(
                                        f"carve: {result.selected_count} selected, "
                                        f"step {result.step_depth_m * 1000:.3f} mm"
                                    )
            time.sleep(0.005)
    finally:
        scene.close()


if __name__ == "__main__":
    main()
