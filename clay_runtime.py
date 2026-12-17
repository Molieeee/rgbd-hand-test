"""泥坯后端：在创建 Open3D 窗口的进程内维护网格与输入源。"""
from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import numpy as np
import open3d as o3d

from render import BooleanClay, Scene
from render.scene import to_scene
from render.studio import clay_studio_pose

DEFAULT_BRUSH_RADIUS_M = .005
# 默认滚筒长与宽刃刀从刃根到刀尖的距离相同。
DEFAULT_ROLLER_LENGTH_M = .049
TOOL_LABELS = {"knife": "刻刀", "wide_knife": "宽刃刻刀"}


def get_index_T(pts):
    p0, p5, p6, p7, p9 = pts[0], pts[5], pts[6], pts[7], pts[9]

    # X轴：指向指尖方向
    x_axis = p7 - p6
    x_axis /= max(np.linalg.norm(x_axis), 1e-9)

    # 手掌法线
    v1 = p5 - p0
    v2 = p9 - p0
    normal = np.cross(v1, v2)
    normal /= np.linalg.norm(normal)

    # Z轴与Y轴
    z_axis = np.cross(x_axis, normal)
    z_axis /= np.linalg.norm(z_axis)
    y_axis = np.cross(z_axis, x_axis)

    T = np.eye(4)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = p6  # 原点绑定在食指近端关节
    return T


def preview_frame(image, previous=None):
    """最小化窗口可能返回空帧或纯背景，保留上一张有效画面。"""
    image = np.asarray(image)
    valid = (image.ndim == 3 and image.shape[0] > 16 and image.shape[1] > 16
             and image.shape[2] == 3 and np.isfinite(image[::16, ::16]).all()
             and np.max(np.std(image[::16, ::16], axis=(0, 1))) > .003)
    return (np.clip(image * 255, 0, 255).astype(np.uint8) if valid else previous), not valid


class MouseProbe:
    """把 Win32 光标位置反投影成相机射线，并检测左键状态。"""

    def __init__(self, scene, plane_y, title):
        self.scene = scene
        self.plane_y = float(plane_y)
        self.user32 = None
        self.hwnd = None
        self._was_left = False
        self._press_xy = None
        self.left_down = False
        self.last_ray = None
        if sys.platform != "win32" or not isinstance(title, str):
            return
        import ctypes
        from ctypes import wintypes

        self.ctypes = ctypes
        self.wintypes = wintypes
        user32 = ctypes.windll.user32
        user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        user32.FindWindowW.restype = wintypes.HWND
        user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetClientRect.restype = wintypes.BOOL
        user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user32.GetAsyncKeyState.restype = ctypes.c_short
        self.user32 = user32
        self.hwnd = user32.FindWindowW(None, title)
        if not self.hwnd:
            print("warning: Open3D window not found; mouse control disabled")

    def _ray(self, x, y, width, height):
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
        """返回 (桌面交点, 相机射线, 是否在窗口内, 左键按下, 按下瞬间, 松开瞬间)。"""
        if self.user32 is None or not self.hwnd:
            return None, None, False, False, False, False
        ctypes = self.ctypes
        wintypes = self.wintypes
        rect = wintypes.RECT()
        if not self.user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
            return None, None, False, False, False, False
        origin = wintypes.POINT(0, 0)
        self.user32.ClientToScreen(self.hwnd, ctypes.byref(origin))
        cursor = wintypes.POINT()
        self.user32.GetCursorPos(ctypes.byref(cursor))
        x = cursor.x - origin.x
        y = cursor.y - origin.y
        inside = 0 <= x < rect.right and 0 <= y < rect.bottom
        left = bool(self.user32.GetAsyncKeyState(0x01) & 0x8000)
        left_pressed = left and not self._was_left
        left_released = (not left) and self._was_left
        self._was_left = left
        self.left_down = left
        ray = self._ray(x, y, rect.right, rect.bottom) if inside else None
        self.last_ray = ray
        return self._plane_hit(ray), ray, inside, left, left_pressed, left_released


def camera_ray_from_pixels(scene, x, y, width, height):
    """从工作台预览画布的像素坐标生成 Open3D 相机射线。"""
    if width <= 0 or height <= 0:
        return None
    params = scene.vis.get_view_control().convert_to_pinhole_camera_parameters()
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


def ray_mesh_hit(scene, ray):
    """射线与当前布尔泥坯显示网格求交，返回 (距离, 场景点, 朝外法线)。"""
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


def tool_pose_for_tip(tool, tip_scene, normal_scene, blade_direction=None):
    """生成让刀尖落在 tip_scene 的 4x4 位姿。

    细刻刀始终让刀身指向表面法线；宽刃刀让刀刃线贴着切平面，并跟随
    鼠标移动方向绕法线旋转，因此可以从不同角度削出平面。
    """
    normal = np.asarray(normal_scene, dtype=np.float64)
    normal /= max(np.linalg.norm(normal), 1e-9)
    up = np.array([0.0, 1.0, 0.0])

    if tool.name == "wide_knife":
        tangent = None
        if blade_direction is not None:
            direction = np.asarray(blade_direction, dtype=np.float64)
            tangent = direction - float(direction @ normal) * normal
            if np.linalg.norm(tangent) < 1e-9:
                tangent = None
        if tangent is None:
            candidate = np.cross(normal, up)
            if np.linalg.norm(candidate) < 1e-9:
                candidate = np.cross(normal, np.array([1.0, 0.0, 0.0]))
            tangent = candidate
        x_axis = tangent / max(np.linalg.norm(tangent), 1e-9)
        y_axis = normal
        z_axis = np.cross(x_axis, y_axis)
        z_axis /= max(np.linalg.norm(z_axis), 1e-9)
        y_axis = np.cross(z_axis, x_axis)
    else:
        x_axis = -normal
        if abs(float(x_axis @ up)) > 0.95:
            up = np.array([0.0, 0.0, 1.0])
        y_axis = up - float(up @ x_axis) * x_axis
        y_axis /= max(np.linalg.norm(y_axis), 1e-9)
        z_axis = np.cross(x_axis, y_axis)
        z_axis /= max(np.linalg.norm(z_axis), 1e-9)
        y_axis = np.cross(z_axis, x_axis)

    rotation = np.column_stack((x_axis, y_axis, z_axis))
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = np.asarray(tip_scene) - rotation @ tool.tip_local
    return pose


class ClaySession:
    """UI 与独立窗口共享的泥坯和工具架交互状态。"""

    def __init__(self, table_top=.18, grab_radius=.08):
        self.clay = BooleanClay(
            radial_segments=144,
            height_segments=72,
            cap_segments=24,
        )
        pose = clay_studio_pose(self.clay, table_top)
        self.clay.set_pose(pose)
        self.initial_pose = pose.copy()
        self.running = True
        self.radius_m = DEFAULT_BRUSH_RADIUS_M
        self.depth_m = .002
        self.skeleton = True
        self.hand_style = "solid"
        self.demo_pinching = False
        self.grid = False
        self.message = "捏合拿起刻刀，靠近泥坯直接切削"
        self._boolean_last_tip = None
        self._boolean_base_manifold = None
        self._boolean_base_vertices = None
        self._boolean_base_scene = None
        self._boolean_cutter_union = None
        self._boolean_cut_count = 0
        self.grab_radius = float(grab_radius)
        self.hovered_tool = None
        self.selected_tool = None

    def _update_brush_settings(self, action):
        radius = float(action.get("brush_radius_m", self.radius_m))
        depth = float(action.get("demo_depth_m", self.depth_m))
        grab_radius = float(action.get("grab_radius_m", self.grab_radius))
        if not np.isfinite([radius, depth, grab_radius]).all():
            raise ValueError("笔刷参数必须为有限数值")
        # 布尔刻刀的直接切削半径（米）：2–10 mm
        self.radius_m = float(np.clip(radius, .002, .010))
        self.depth_m = float(np.clip(depth, .001, .03))
        self.grab_radius = float(np.clip(grab_radius, .03, .15))

    def reset_boolean_stroke(self):
        self._boolean_last_tip = None
        self._boolean_base_manifold = None
        self._boolean_base_vertices = None
        self._boolean_base_scene = None
        self._boolean_cutter_union = None

    def distance_to_clay(self, point_local) -> float:
        """刀尖到当前泥坯表面的近似距离，用于判断碰到/离开。"""
        from scipy.spatial import cKDTree

        vertices = self.clay.vertices_local
        if len(vertices) == 0:
            return float("inf")
        distance, _ = cKDTree(vertices).query(
            np.asarray(point_local, dtype=np.float64)
        )
        return float(distance)

    def contact_distance(self, point_local) -> float:
        """当前笔画内用起点表面测距离，避免表面被削低后误判为抬笔。"""
        if self._boolean_base_scene is not None:
            closest = self._boolean_base_scene.compute_closest_points(
                o3d.core.Tensor(
                    [np.asarray(point_local, dtype=np.float32)],
                    dtype=o3d.core.Dtype.Float32,
                )
            )["points"].numpy()
            return float(
                np.linalg.norm(
                    np.asarray(closest[0], dtype=np.float64)
                    - np.asarray(point_local, dtype=np.float64)
                )
            )
        return self.distance_to_clay(point_local)

    def _boolean_carve(self, tip_clay, knife_dir_clay, radius, depth):
        """用布尔差刀具沿刀尖轨迹切削；一笔只挖一层。"""
        import trimesh

        tip = np.asarray(tip_clay, dtype=np.float64)
        direction = np.asarray(knife_dir_clay, dtype=np.float64)
        length = float(np.linalg.norm(direction))
        if length < 1e-9:
            direction = np.array([0.0, 0.0, -1.0])
        else:
            direction /= length
        # UI 的“刻刀半径”直接对应 cutter 半径（2–10 mm）。
        cutter_radius = float(np.clip(radius, 0.0020, 0.0100))

        if self._boolean_base_manifold is None:
            self._boolean_base_manifold = self.clay.snapshot_manifold()
            self._boolean_base_vertices = self.clay.vertices_local.copy()
            base_scene = o3d.t.geometry.RaycastingScene()
            base_scene.add_triangles(
                o3d.t.geometry.TriangleMesh(
                    o3d.core.Tensor(
                        np.asarray(self._boolean_base_vertices, dtype=np.float32),
                        dtype=o3d.core.Dtype.Float32,
                    ),
                    o3d.core.Tensor(
                        np.asarray(self.clay.triangles, dtype=np.uint32),
                        dtype=o3d.core.Dtype.UInt32,
                    ),
                )
            )
            self._boolean_base_scene = base_scene
            self._boolean_cutter_union = None

        if self._boolean_base_scene is None:
            return False
        closest = self._boolean_base_scene.compute_closest_points(
            o3d.core.Tensor(
                [tip.astype(np.float32)],
                dtype=o3d.core.Dtype.Float32,
            )
        )["points"].numpy()
        target = np.asarray(closest[0], dtype=np.float64)
        if float(np.linalg.norm(target - tip)) > 0.035:
            return False
        last = self._boolean_last_tip
        if last is None:
            cut_point = target
        else:
            cut_point = 0.5 * target + 0.5 * last
        move = (
            float("inf")
            if last is None
            else float(np.linalg.norm(cut_point - last))
        )

        cutters = []
        if last is None:
            cut_point = target
            cutter = trimesh.creation.icosphere(
                subdivisions=2, radius=cutter_radius
            )
            cutter.apply_translation(cut_point)
            cutters.append(cutter)
        else:
            if move < 0.0005:
                return False
            if move > 0.20:
                self.reset_boolean_stroke()
                return False

            def _project_to_base(point):
                closest = self._boolean_base_scene.compute_closest_points(
                    o3d.core.Tensor(
                        [np.asarray(point, dtype=np.float32)],
                        dtype=o3d.core.Dtype.Float32,
                    )
                )["points"].numpy()
                return np.asarray(closest[0], dtype=np.float64)

            # 大面积旋转/快速移动时不要直接结束笔画，而是沿路径细分并
            # 投影回笔画起点表面，避免每帧只留下一个独立球坑。
            steps = max(1, int(np.ceil(move / 0.012)))
            previous = last
            for index in range(1, steps + 1):
                fraction = index / steps
                sample = last + (cut_point - last) * fraction
                endpoint = _project_to_base(sample) if steps > 1 else cut_point
                segment = float(np.linalg.norm(endpoint - previous))
                if segment < 1e-6:
                    previous = endpoint
                    continue
                cutter = trimesh.creation.capsule(
                    height=segment, radius=cutter_radius, count=[8, 8]
                )
                rotation = trimesh.geometry.align_vectors(
                    [0.0, 0.0, 1.0], (endpoint - previous) / segment
                )
                cutter.apply_transform(rotation)
                cutter.apply_translation(previous)
                cutters.append(cutter)
                previous = endpoint
            cut_point = previous
        if not cutters:
            return False

        cutter_union = None
        for cutter in cutters:
            cutter_manifold = BooleanClay.cutter_manifold(cutter)
            if cutter_manifold is None:
                return False
            try:
                cutter_union = (
                    cutter_manifold
                    if cutter_union is None
                    else cutter_union + cutter_manifold
                )
            except Exception as exc:
                self.message = f"布尔并集失败：{exc}"
                return False
        try:
            self._boolean_cutter_union = (
                cutter_union
                if self._boolean_cutter_union is None
                else self._boolean_cutter_union + cutter_union
            )
        except Exception as exc:
            self.message = f"布尔并集失败：{exc}"
            return False

        if not self.clay.apply_union_cut(
            self._boolean_base_manifold, self._boolean_cutter_union
        ):
            return False
        self._boolean_last_tip = cut_point.copy()
        self._boolean_cut_count += 1
        self.message = (
            f"布尔切削中：刻刀半径 {cutter_radius * 1000:.1f} mm，一笔只挖一层。"
        )
        return True

    def carve_at(self, tip_clay, knife_dir_clay, radius=0.005, depth=0.002):
        """沿刀尖轨迹用布尔刀体直接切削泥坯。"""
        if not self.running:
            return False
        return self._boolean_carve(tip_clay, knife_dir_clay, radius, depth)

    @property
    def roller_length_m(self):
        return DEFAULT_ROLLER_LENGTH_M * (self.radius_m / DEFAULT_BRUSH_RADIUS_M)

    def _blade_sweep_cutter(self, start_root, start_tip, end_root, end_tip):
        """滚筒居中于刃口，轴线沿刀刃在水平面上的投影，两端为平面。"""
        from manifold3d import Manifold, OpType

        endpoints = (start_root, start_tip, end_root, end_tip)
        if any(np.shape(point) != (3,) for point in endpoints):
            return None
        points = np.asarray(endpoints, dtype=np.float64)
        if not np.isfinite(points).all():
            return None
        blades = points.reshape(2, 2, 3)
        centers = blades.mean(axis=1)
        directions = blades[:, 1] - blades[:, 0]
        if np.any(np.linalg.norm(directions, axis=1) < 1e-9):
            return None
        # 刀刃竖直时水平投影退化，滚筒沿泥坯局部 X 轴横放。
        yaw = np.degrees(np.arctan2(directions[:, 0], directions[:, 2]))
        yaw[np.linalg.norm(directions[:, [0, 2]], axis=1) < 1e-9] = 90.0
        # 圆柱两端等价，按最短转角插值，避免掉头时多切半圈。
        turn = (yaw[1] - yaw[0] + 90.0) % 180.0 - 90.0
        # 第四个参数在 manifold3d 3.x 叫 circular_segments，4.x 叫 quality。
        # 两端半径相同，按位置传入圆周分段数以兼容两个版本。
        roller = Manifold.cylinder(
            self.roller_length_m, self.radius_m, self.radius_m, 48, center=True
        )

        def at(t):
            center = centers[0] + t * (centers[1] - centers[0])
            return roller.rotate((0.0, yaw[0] + t * turn, 0.0)).translate(tuple(center))

        previous = at(0.0)
        if abs(turn) < 1e-9 and np.array_equal(centers[0], centers[1]):
            return previous
        # 平移时两端圆柱的凸包就是连续扫掠体。转向时分段，限制凸包多削的范围。
        steps = max(1, int(np.ceil(abs(turn) / 10.0)))
        pieces = []
        for i in range(1, steps + 1):
            current = at(i / steps)
            pieces.append(Manifold.batch_hull([previous, current]))
            previous = current
        return Manifold.batch_boolean(pieces, OpType.Add)

    def _roller_intersects(self, cutter):
        # 以当前泥坯实体为准，空走或重复经过已挖空的槽不计作新的一刀。
        return (cutter is not None
                and (self.clay.snapshot_manifold() ^ cutter).volume() > 1e-15)

    def blade_touches_clay(self, blade_root_clay, tip_clay):
        """判断当前位置的宽刃滚筒是否进入陶泥。"""
        return self._roller_intersects(self._blade_sweep_cutter(
            blade_root_clay, tip_clay, blade_root_clay, tip_clay
        ))

    def shave_line_at(self, start_blade_root_clay, start_tip_clay,
                      end_blade_root_clay, end_tip_clay):
        """用实际的滚筒扫掠体做布尔差，切断时只保留最大的主泥坯。"""
        if not self.running:
            return False
        cutter = self._blade_sweep_cutter(
            start_blade_root_clay, start_tip_clay, end_blade_root_clay, end_tip_clay
        )
        if not self._roller_intersects(cutter):
            return False
        if not self.clay.apply_union_cut(self.clay.snapshot_manifold(), cutter):
            return False
        self._boolean_cut_count += 1
        self.message = (
            f"宽刃刀滚筒切削中，半径 {self.radius_m * 1000:.1f} mm，"
            f"长度 {self.roller_length_m * 1000:.1f} mm"
        )
        return True

    def action(self, action, first_person=True):
        kind = action.get("type")
        if kind in ("start", "pause"):
            self.running = kind == "start"
            if not self.running:
                self.reset_boolean_stroke()
        elif kind == "configure":
            style = action.get("hand_style", self.hand_style)
            if style not in ("solid", "skeleton"):
                raise ValueError("手部显示模式无效")
            self._update_brush_settings(action)
            self.skeleton = bool(action.get("skeleton", self.skeleton))
            self.hand_style = style
            self.grid = bool(action.get("grid", self.grid))
        elif kind == "dent":
            self.message = "布尔切削模式不支持固定凹坑，请拿刻刀直接切削"
        elif kind == "demo_flatten":
            self.message = "布尔切削模式不支持固定抹平，请拿刻刀直接切削"
        elif kind == "demo_shave":
            half = DEFAULT_ROLLER_LENGTH_M / 2
            root = np.array([-half, 0.0, -self.clay.radius])
            tip = np.array([half, 0.0, -self.clay.radius])
            self.shave_line_at(root, tip, root, tip)
        elif kind == "reset":
            self.clay.reset()
            self.clay.set_pose(self.initial_pose)
            self.reset_boolean_stroke()
            self._boolean_cut_count = 0
            self.hovered_tool = None
            self.selected_tool = None
            self.message = "已恢复初始泥坯和工具状态"
        elif kind == "turn":
            angle = float(action.get("angle", .15))
            if not np.isfinite(angle):
                raise ValueError("旋转角必须为有限数值")
            pose = self.clay.pose_scene
            c, s = np.cos(angle), np.sin(angle)
            pose[:3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ pose[:3, :3]
            self.clay.set_pose(pose)
        elif kind == "demo_hand":
            self.demo_pinching = bool(action.get("pinching", False))
        elif kind == "tool_hover":
            name = action.get("tool")
            if name not in TOOL_LABELS:
                raise ValueError("未知工具")
            self.hovered_tool = name
            self.message = f"已悬停{TOOL_LABELS[name]}，点击「拿取刻刀」或用手捏合选取"
        elif kind == "tool_select":
            name = action.get("tool")
            if name not in TOOL_LABELS:
                raise ValueError("未知工具")
            self.selected_tool = name
            self.message = f"已选取{TOOL_LABELS[name]}，可点击「放回刻刀」归位"
        elif kind == "tool_release":
            self.selected_tool = None
            self.reset_boolean_stroke()
            self.message = "刻刀已放回工具架"

    def snapshot(self):
        center = self.clay.pose_scene[:3, 3] * [1, -1, -1]
        return {"scene_kind": "clay", "running": self.running,
                "brush_radius_m": self.radius_m, "demo_depth_m": self.depth_m,
                "roller_length_m": self.roller_length_m,
                "mesh_version": self.clay.version,
                "vertex_count": len(self.clay.vertices_local),
                "triangle_count": len(self.clay.triangles),
                "topology_version": self.clay.topology_version,
                "changed_vertices": int(self._boolean_cut_count),
                "boolean_clay": True,
                "boolean_cuts": int(self._boolean_cut_count),
                "hand_style": self.hand_style,
                "message": self.message, "hit": False, "sculpting": False,
                "clay_center_m": center.tolist(),
                "grab_radius_m": self.grab_radius,
                "tool_shelf": [
                    {"name": name, "label": label}
                    for name, label in TOOL_LABELS.items()
                ],
                "tool_hovered": self.hovered_tool,
                "tool_selected": self.selected_tool}


def run_clay(args, publish=None, poll_actions=None, should_stop=None):
    """单独运行或由工作台子进程调用；publish/poll_actions 均为非阻塞接口。"""
    from perception import assign_hand_slots, handedness_label

    session = ClaySession(
        args.table_top,
        grab_radius=args.grab_radius,
    )
    active_tool = None
    T_index_tool = None
    grabbing_hand_slot = None
    last_wide_root_clay = None
    last_wide_tip_clay = None
    knife_missing_frames = 0
    knife_on_clay = False
    clay_missing_frames = 0
    mouse_tool = None
    mouse_probe = None
    mouse_prev_root = None
    mouse_prev_tip = None
    mouse_prev_point_scene = None
    mouse_camera_lock = None
    mouse_pointer = None
    mouse_button_down = False
    mouse_left_was_down = False

    # 坐标变换矩阵：相机系转场景系
    M3 = np.diag([1.0, -1.0, -1.0])

    scene = source = landmarker = recorder = None
    selected_source = args.source
    error = ""
    hands, camera = [], None
    preview = None
    depth_enabled = False
    frames = 0
    started = last_publish = time.perf_counter()
    filters, fsms = [], []
    provider = depth_provider = None
    next_read = 0.0
    pinch_previous = [False, False]
    last_scene_update = time.perf_counter()

    def close_input():
        nonlocal source, landmarker, recorder, hands, camera, depth_enabled
        for resource in (recorder, landmarker, source):
            if resource is not None:
                try:
                    resource.close()
                except Exception as exc:
                    print(f"输入资源关闭失败：{exc}", flush=True)
        source = landmarker = recorder = None
        hands, camera, depth_enabled = [], None, False

    def open_input(name):
        nonlocal source, landmarker, recorder, filters, fsms, provider, depth_provider
        nonlocal selected_source, error, frames, started, next_read
        close_input()
        selected_source, error = name, ""
        frames, started, next_read = 0, time.perf_counter(), 0.0
        if name == "demo":
            return
        try:
            from main import build_source
            from capture import Recorder
            from perception import (
                EMAFilter,
                HandLandmarkerWrapper,
                WebcamHand3D,
            )
            from interaction import GestureFSM
            config = SimpleNamespace(**vars(args))
            config.source = name
            source = build_source(config)
            landmarker = HandLandmarkerWrapper(model_path=args.model)
            recorder = Recorder(args.record) if args.record else None
            provider = WebcamHand3D(anchor_z=.5, aspect=args.width / args.height)
            depth_provider = None
            alpha = 0.85 if name in ("orbbec", "replay") else args.ema
            filters = [EMAFilter(alpha=alpha) for _ in range(2)]
            fsms = [GestureFSM() for _ in range(2)]
        except (Exception, SystemExit) as exc:
            close_input()
            error = f"输入源 {name} 启动失败：{exc}"
            print(error, flush=True)

    try:
        scene = Scene(window_name="Pottery Studio | T/Y knives  G release  R reset  Q quit",
                      clay=session.clay, width=args.width, height=args.height,
                      focus_distance=.5, look_at_y=args.table_top - session.clay.height / 2,
                      table_top=args.table_top, first_person=args.view == "first",
                      eye_distance=args.eye_distance, eye_height=args.eye_height,
                      show_box=False, show_tool_rack=True)
        mouse_probe = MouseProbe(
            scene, -args.table_top + 0.02, scene.vis.get_window_name()
        )

        def sync_tool_state():
            if scene.tool_rack is None:
                return
            session.hovered_tool = scene.tool_rack.hovered
            session.selected_tool = scene.tool_rack.selected

        def camera_pose(tool_name):
            T_scene = scene.tool_rack.tools[tool_name].T0
            T_tool_cam = np.eye(4)
            T_tool_cam[:3, :3] = M3 @ T_scene[:3, :3] @ M3
            T_tool_cam[:3, 3] = M3 @ T_scene[:3, 3]
            return T_tool_cam

        def end_clay_contact():
            """离开泥坯：结束当前笔画并重置起点快照。"""
            nonlocal knife_on_clay, clay_missing_frames
            if not knife_on_clay:
                return
            knife_on_clay = False
            clay_missing_frames = 0
            session.reset_boolean_stroke()
            session.message = "已离开泥坯，结束这一笔"

        def release_active_tool(message=None):
            nonlocal active_tool, T_index_tool, grabbing_hand_slot
            nonlocal last_wide_root_clay, last_wide_tip_clay
            nonlocal knife_missing_frames
            if active_tool is None:
                return
            end_clay_contact()
            released = active_tool
            scene.tool_rack.set_pose(released, scene.tool_rack.tools[released].T0)
            scene.select_tool(None)
            active_tool = None
            T_index_tool = None
            grabbing_hand_slot = None
            knife_missing_frames = 0
            last_wide_root_clay = None
            last_wide_tip_clay = None
            session.reset_boolean_stroke()
            session.message = message or f"已松开{TOOL_LABELS[released]}，返回原位"

        def release_mouse_tool(message=None):
            nonlocal mouse_tool, mouse_prev_root, mouse_prev_tip, mouse_camera_lock
            nonlocal mouse_pointer, mouse_button_down, mouse_left_was_down
            nonlocal mouse_prev_point_scene
            if mouse_tool is None:
                return
            released = mouse_tool
            scene.tool_rack.set_pose(released, scene.tool_rack.tools[released].T0)
            scene.select_tool(None)
            mouse_tool = None
            mouse_prev_root = None
            mouse_prev_tip = None
            mouse_prev_point_scene = None
            mouse_camera_lock = None
            mouse_pointer = None
            mouse_button_down = False
            mouse_left_was_down = False
            session.reset_boolean_stroke()
            session.selected_tool = None
            session.message = message or f"已放下{TOOL_LABELS[released]}"

        def apply(action):
            nonlocal last_wide_root_clay, last_wide_tip_clay
            nonlocal mouse_tool, mouse_prev_root, mouse_prev_tip, mouse_camera_lock
            nonlocal mouse_pointer, mouse_button_down, mouse_left_was_down
            nonlocal mouse_prev_point_scene
            if action.get("type") == "source":
                name = action.get("source")
                if name not in ("demo", "webcam", "orbbec", "replay"):
                    raise ValueError("未知输入源")
                release_active_tool()
                release_mouse_tool()
                open_input(name)
            elif action.get("type") == "view":
                scene._frame_view()
            elif action.get("type") == "orbit":
                scene.vis.get_view_control().rotate(float(action.get("dx", 0)), float(action.get("dy", 0)))
            elif action.get("type") == "zoom":
                scene.vis.get_view_control().scale(1.0 if float(action.get("factor", 1)) < 1 else -1.0)
            elif action.get("type") == "tool_hover":
                name = action.get("tool")
                if scene.tool_rack is None or name not in scene.tool_rack.tools:
                    raise ValueError("未知工具")
                scene.set_tool_pointer(scene.tool_rack.tool_positions()[name])
                sync_tool_state()
                session.action(action, scene.first_person)
            elif action.get("type") == "tool_select":
                name = action.get("tool")
                scene.select_tool(name)
                sync_tool_state()
                session.action(action, scene.first_person)
            elif action.get("type") == "mouse_select":
                name = action.get("tool")
                if scene.tool_rack is None or name not in scene.tool_rack.tools:
                    raise ValueError("未知工具")
                release_active_tool()
                mouse_tool = name
                mouse_prev_root = None
                mouse_prev_tip = None
                mouse_prev_point_scene = None
                mouse_camera_lock = None
                mouse_pointer = None
                mouse_button_down = False
                mouse_left_was_down = False
                scene.select_tool(name)
                sync_tool_state()
                session.action({"type": "tool_select", "tool": name}, scene.first_person)
                session.message = f"已选取{TOOL_LABELS[name]}，移动鼠标，左键按住切削"
            elif action.get("type") == "mouse_pointer":
                try:
                    width = float(action.get("width", 0))
                    height = float(action.get("height", 0))
                    if width > 0 and height > 0:
                        mouse_pointer = (
                            float(action.get("x", 0)),
                            float(action.get("y", 0)),
                            width,
                            height,
                        )
                except (TypeError, ValueError):
                    mouse_pointer = None
            elif action.get("type") == "mouse_down":
                mouse_button_down = True
            elif action.get("type") == "mouse_up":
                mouse_button_down = False
                if mouse_pointer is None:
                    mouse_left_was_down = False
                    mouse_camera_lock = None
                    mouse_prev_root = None
                    mouse_prev_tip = None
                    mouse_prev_point_scene = None
                    session.reset_boolean_stroke()
            elif action.get("type") == "mouse_leave":
                mouse_pointer = None
            elif action.get("type") == "mouse_release":
                release_mouse_tool()
                scene.select_tool(None)
                sync_tool_state()
                session.action({"type": "tool_release"}, scene.first_person)
            elif action.get("type") == "tool_release":
                release_active_tool()
                release_mouse_tool()
                scene.select_tool(None)
                sync_tool_state()
                session.action(action, scene.first_person)
            else:
                previous_radius = session.radius_m
                session.action(action, scene.first_person)
                if session.radius_m != previous_radius:
                    last_wide_root_clay = last_wide_tip_clay = None
                if action.get("type") == "reset":
                    release_active_tool()
                    release_mouse_tool()
                    scene.reset_tools()
                elif not session.running:
                    release_active_tool()
                    release_mouse_tool()
                    sync_tool_state()
                scene.set_grid_visible(session.grid)
                scene.update_clay()

        def key(action):
            def callback(vis):
                apply(action)
                return False

            return callback

        for letter, action in (("R", {"type": "reset"}),
                               ("V", {"type": "view"}), ("A", {"type": "turn", "angle": -.15}),
                               ("F", {"type": "turn", "angle": .15}),
                               ("T", {"type": "mouse_select", "tool": "knife"}),
                               ("H", {"type": "tool_hover", "tool": "knife"}),
                               ("Y", {"type": "mouse_select", "tool": "wide_knife"}),
                               ("U", {"type": "tool_hover", "tool": "wide_knife"}),
                               ("G", {"type": "mouse_release"})):
            scene.vis.register_key_callback(ord(letter), key(action))
        open_input(selected_source)
        print("统一场景已启动：T 细刻刀，Y 宽刃刻刀，G 放下，鼠标左键切削，"
              "A/F 转动，V 视角，Q 退出", flush=True)
        while not (should_stop and should_stop()):
            quit_requested = False
            for action in (poll_actions() if poll_actions else []):
                if action.get("type") == "quit":
                    quit_requested = True
                    break
                try:
                    apply(action)
                except Exception as exc:
                    session.message = str(exc)
            if quit_requested:
                break
            now = time.perf_counter()
            if selected_source == "demo":
                # 明确标注的静态显示夹具，不经过手势雕刻/拾取链路。
                from render.hand_asset import demo_hand_points
                hands = [{"slot": slot,
                          "points_3d_m": demo_hand_points(session.demo_pinching, label),
                          "synthetic": True, "handedness": label,
                          "pinching": session.demo_pinching, "open_palm": not session.demo_pinching,
                          "fist": False, "pinch_ratio": .25 if session.demo_pinching else .95}
                         for slot, label in enumerate(("right", "left"))]
            if session.running and source is not None and now >= next_read:
                try:
                    frame = source.read()
                    if frame is None:
                        close_input()
                        error = "输入源结束或读取失败；泥坯仍可观察。可重新选择输入源。"
                    else:
                        if recorder is not None:
                            recorder.write(frame)
                        result = landmarker.detect(frame.color, frame.timestamp_ms)
                        depth_enabled = frame.has_depth
                        if frame.has_depth:
                            from perception import DepthHand3D
                            if depth_provider is None:
                                depth_provider = DepthHand3D()
                            current_provider = depth_provider
                        else:
                            provider.aspect = frame.color.shape[1] / frame.color.shape[0]
                            current_provider = provider
                        hand_count = min(
                            len(result.hand_landmarks),
                            len(result.hand_world_landmarks),
                            len(filters),
                        )
                        detected_handedness = getattr(result, "handedness", ()) or ()
                        labels = [
                            handedness_label(detected_handedness[i])
                            if i < len(detected_handedness) else None
                            for i in range(hand_count)
                        ]
                        assigned_slots = assign_hand_slots(labels, max_hands=len(filters))
                        observations = [None] * len(filters)
                        landmarks_by_slot = {}
                        for i, (landmarks, world) in enumerate(zip(
                                result.hand_landmarks, result.hand_world_landmarks)):
                            if i >= hand_count:
                                break
                            slot = assigned_slots[i]
                            if slot is None:
                                continue
                            points = filters[slot].update(current_provider.to_camera3d(
                                landmarks, world, frame.depth, frame.K))
                            state = fsms[slot].update(points)
                            label = labels[i] or "right"
                            observations[slot] = ({"slot": slot, "points_3d_m": points,
                                                   "handedness": label,
                                                   "pinching": state.pinching, "open_palm": state.open_palm,
                                                   "fist": state.fist,
                                                   "pinch_ratio": state.pinch_ratio,
                                                   "pinch_point": state.pinch_point,
                                                   "hand_T": state.hand_T})
                            landmarks_by_slot[slot] = landmarks
                        hands = [hand for hand in observations if hand is not None]
                        for slot, observation in enumerate(observations):
                            if observation is None:
                                filters[slot].reset()
                                fsms[slot].reset()
                        pointer_candidates = []
                        for hand in hands:
                            point = hand.get("pinch_point")
                            if point is not None:
                                pointer_candidates.append(
                                    (hand["slot"], to_scene(np.asarray(point)))
                                )
                        hands_by_slot = {hand["slot"]: hand for hand in hands}
                        hovered = None
                        if session.running:
                            for slot, pointer in pointer_candidates:
                                candidate = scene.set_tool_pointer(pointer)
                                if candidate is not None:
                                    hovered = candidate
                                    hand = hands_by_slot[slot]
                                    if hand.get("pinching") and not pinch_previous[slot]:
                                        scene.select_tool(candidate)
                                        session.message = "已通过捏合选取刻刀"
                                    break
                            if hovered is None:
                                scene.set_tool_pointer(None)
                            sync_tool_state()
                        observed_slots = {hand["slot"] for hand in hands}
                        for slot in range(len(pinch_previous)):
                            pinch_previous[slot] = (
                                bool(hands_by_slot[slot].get("pinching"))
                                if slot in observed_slots else False
                            )
                        from main import draw_hand_2d
                        mirror = args.view == "first" and not args.no_mirror
                        camera = frame.color[:, ::-1].copy() if mirror else frame.color.copy()
                        for hand in hands:
                            landmarks = landmarks_by_slot[hand["slot"]]
                            draw_hand_2d(
                                camera,
                                landmarks,
                                hand["pinching"],
                                mirror,
                            )
                        frames += 1
                        if selected_source == "replay":
                            next_read = now + 1 / max(getattr(source, "fps", 30), 1)
                except Exception as exc:
                    close_input()
                    error = f"输入处理失败：{exc}"
            now = time.perf_counter()
            scene_dt = max(now - last_scene_update, .001)
            last_scene_update = now
            if session.running:
                left_hand = next((h for h in hands if h.get("handedness") == "left"), None)
                if left_hand and left_hand.get("fist", False):
                    angle = -1.5 * scene_dt  # 1.5 弧度/秒，如果觉得慢可以改大
                    session.action({"type": "turn", "angle": angle}, scene.first_person)
                    scene.update_clay()  # 立即刷新泥坯
                    if "左手握拳：泥坯旋转中" not in session.message:
                        session.message = "左手握拳：泥坯旋转中"
                else:
                    if "左手握拳：泥坯旋转中" in session.message:
                        session.message = "已停止旋转"

                tip_on_clay = False
                if scene.tool_rack is not None and mouse_tool is None:
                    if active_tool is None:
                        pinching_hand = next(
                            (h for h in hands
                             if not h.get("synthetic") and h.get("pinching") and h.get("handedness") == "right"),
                            None,
                        )
                    else:
                        pinching_hand = next(
                            (h for h in hands
                             if not h.get("synthetic") and h.get("pinching")
                             and h.get("handedness") == "right"
                             and h.get("slot") == grabbing_hand_slot),
                            None,
                        )

                    if pinching_hand and active_tool is None:
                        pinch_point = np.asarray(pinching_hand["pinch_point"], dtype=np.float64)
                        grab_candidates = [
                            (float(np.linalg.norm(pinch_point - M3 @ tool.grab_point)), name)
                            for name, tool in scene.tool_rack.tools.items()
                        ]
                        grab_distance, grabbed_tool = min(grab_candidates)
                        if grab_distance < session.grab_radius:
                            active_tool = grabbed_tool
                            knife_missing_frames = 0
                            grabbing_hand_slot = pinching_hand["slot"]
                            T_index = get_index_T(pinching_hand["points_3d_m"])
                            T_tool_cam_init = camera_pose(active_tool)
                            T_index_tool = np.linalg.inv(T_index[:3, :3]) @ (T_tool_cam_init[:3, 3] - T_index[:3, 3])
                            scene.select_tool(active_tool)
                            sync_tool_state()
                            session.message = (f"已拿起{TOOL_LABELS[active_tool]}，沿泥坯移动即可雕刻")

                    if pinching_hand and active_tool is not None:
                        T_index = get_index_T(pinching_hand["points_3d_m"])
                        T_tool_cam = np.eye(4)
                        T_tool_cam[:3, :3] = T_index[:3, :3]
                        T_tool_cam[:3, 3] = T_index[:3, :3] @ T_index_tool + T_index[:3, 3]
                        T_scene = np.eye(4)
                        T_scene[:3, :3] = M3 @ T_tool_cam[:3, :3] @ M3
                        T_scene[:3, 3] = M3 @ T_tool_cam[:3, 3]
                        scene.tool_rack.set_pose(active_tool, T_scene)

                        tool = scene.tool_rack.tools[active_tool]
                        p_root_scene = (
                                T_scene[:3, :3] @ tool.blade_root_local + T_scene[:3, 3]
                        )
                        p_tip_scene = T_scene[:3, :3] @ tool.tip_local + T_scene[:3, 3]
                        tool_dir_scene = T_scene[:3, :3] @ np.array([1.0, 0.0, 0.0])
                        pose = session.clay.pose_scene
                        p_root_clay = pose[:3, :3].T @ (p_root_scene - pose[:3, 3])
                        p_tip_clay = pose[:3, :3].T @ (p_tip_scene - pose[:3, 3])
                        tool_dir_clay = pose[:3, :3].T @ tool_dir_scene
                        tool_dir_clay /= max(np.linalg.norm(tool_dir_clay), 1e-9)

                        if active_tool == "wide_knife":
                            # 检查整段扫掠，快速移动时即使两帧都在泥坯外也不会漏切。
                            if (last_wide_root_clay is None or last_wide_tip_clay is None
                                    or np.linalg.norm(p_root_clay - last_wide_root_clay) > .12
                                    or np.linalg.norm(p_tip_clay - last_wide_tip_clay) > .12):
                                last_wide_root_clay = p_root_clay
                                last_wide_tip_clay = p_tip_clay
                            tip_on_clay = session.shave_line_at(
                                last_wide_root_clay, last_wide_tip_clay, p_root_clay, p_tip_clay
                            )
                            if tip_on_clay:
                                scene.update_clay()
                            last_wide_root_clay = p_root_clay
                            last_wide_tip_clay = p_tip_clay
                        else:
                            # 笔画内以起点表面为基准，避免表面被削低后误判为抬笔。
                            contact_limit = 0.035 if knife_on_clay else 0.025
                            tip_on_clay = session.contact_distance(p_tip_clay) <= contact_limit
                            if tip_on_clay and session.carve_at(
                                    p_tip_clay, tool_dir_clay,
                                    radius=session.radius_m, depth=session.depth_m,
                            ):
                                scene.update_clay()

                    if active_tool is not None and pinching_hand is None:
                        last_wide_root_clay = last_wide_tip_clay = None
                        knife_missing_frames += 1
                        if knife_missing_frames >= 6:
                            end_clay_contact()
                            release_active_tool()
                            sync_tool_state()
                    else:
                        knife_missing_frames = 0

                if knife_on_clay and not tip_on_clay:
                    clay_missing_frames += 1
                    if clay_missing_frames >= 4:
                        end_clay_contact()
                elif tip_on_clay:
                    knife_on_clay = True
                    clay_missing_frames = 0

            if mouse_tool is not None:
                if mouse_pointer is not None:
                    ray = camera_ray_from_pixels(scene, *mouse_pointer)
                    left_down = mouse_button_down
                    left_pressed = left_down and not mouse_left_was_down
                    left_released = (not left_down) and mouse_left_was_down
                    mouse_left_was_down = left_down
                    point = None
                    if ray is not None:
                        center, direction = ray
                        if abs(direction[1]) > 1e-8:
                            scale = ((-args.table_top + 0.02) - center[1]) / direction[1]
                            if scale > 0:
                                point = center + scale * direction
                    mouse_camera_lock = None
                elif mouse_probe is not None:
                    if mouse_camera_lock is not None and mouse_probe.left_down:
                        scene.vis.get_view_control().convert_from_pinhole_camera_parameters(
                            mouse_camera_lock, True
                        )
                    point, ray, inside, left_down, left_pressed, left_released = (
                        mouse_probe.update()
                    )
                else:
                    point = ray = None
                    left_down = left_pressed = left_released = False
                hit = ray_mesh_hit(scene, ray)
                if hit is not None:
                    _, hit_point, hit_normal = hit
                    on_clay = True
                elif point is not None:
                    hit_point = point
                    hit_normal = np.array([0.0, 1.0, 0.0])
                    on_clay = False
                else:
                    hit_point = None
                    hit_normal = None
                    on_clay = False
                if left_pressed and left_down:
                    mouse_camera_lock = (
                        scene.vis.get_view_control()
                        .convert_to_pinhole_camera_parameters()
                    )
                if hit_point is not None:
                    tool = scene.tool_rack.tools[mouse_tool]
                    blade_dir = None
                    if (mouse_tool == "wide_knife"
                            and mouse_prev_point_scene is not None):
                        blade_dir = hit_point - mouse_prev_point_scene
                    T_scene = tool_pose_for_tip(
                        tool, hit_point, hit_normal, blade_direction=blade_dir
                    )
                    scene.tool_rack.set_pose(mouse_tool, T_scene)
                    mouse_prev_point_scene = hit_point.copy()
                    if left_down and on_clay:
                        pose = session.clay.pose_scene
                        rotation = pose[:3, :3]
                        translation = pose[:3, 3]
                        p_local = rotation.T @ (hit_point - translation)
                        n_local = rotation.T @ hit_normal
                        n_local /= max(np.linalg.norm(n_local), 1e-9)
                        if mouse_tool == "wide_knife":
                            root_scene = (
                                T_scene[:3, :3] @ tool.blade_root_local
                                + T_scene[:3, 3]
                            )
                            root_local = rotation.T @ (root_scene - translation)
                            if mouse_prev_root is None or mouse_prev_tip is None:
                                mouse_prev_root = root_local.copy()
                                mouse_prev_tip = p_local.copy()
                            if session.shave_line_at(
                                mouse_prev_root, mouse_prev_tip,
                                root_local, p_local,
                            ):
                                scene.update_clay()
                            mouse_prev_root = root_local.copy()
                            mouse_prev_tip = p_local.copy()
                        else:
                            direction_scene = T_scene[:3, :3] @ np.array(
                                [1.0, 0.0, 0.0]
                            )
                            direction_local = rotation.T @ direction_scene
                            direction_local /= max(
                                np.linalg.norm(direction_local), 1e-9
                            )
                            if session.carve_at(
                                p_local, direction_local,
                                radius=session.radius_m, depth=session.depth_m,
                            ):
                                scene.update_clay()
                if left_released:
                    mouse_camera_lock = None
                    mouse_prev_root = None
                    mouse_prev_tip = None
                    mouse_prev_point_scene = None
                    session.reset_boolean_stroke()

            scene.set_hand_style(session.hand_style)
            active_hands = [
                h for h in hands
                if not (active_tool is not None and h["slot"] == grabbing_hand_slot)
            ]
            scene.update_hands([h["points_3d_m"] for h in active_hands] if session.skeleton else [],
                               [h["pinching"] for h in active_hands] if session.skeleton else [],
                               [h.get("handedness", "right") for h in active_hands]
                               if session.skeleton else [])
            if not scene.render():
                break
            if publish and now - last_publish >= .1:
                snap = session.snapshot()
                image = np.asarray(scene.vis.capture_screen_float_buffer(do_render=False))
                preview, view_suspended = preview_frame(image, preview)
                snap.update(source=selected_source, hands=hands, camera_bgr=camera,
                            depth_enabled=depth_enabled, error=error,
                            fps=frames / max(now - started, .001),
                            scene_rgb=preview, view_suspended=view_suspended)
                publish(snap)
                last_publish = now
            time.sleep(.005)
    finally:
        try:
            close_input()
        finally:
            if scene is not None:
                scene.close()
            if session.clay is not None:
                session.clay.close()
    return 0
