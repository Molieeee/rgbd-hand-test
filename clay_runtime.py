"""泥坯后端：在创建 Open3D 窗口的进程内维护网格与输入源。"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import open3d as o3d

from interaction import FallingObject, Manipulator
from render import BooleanClay, Scene
from render.scene import to_scene
from render.studio import clay_studio_pose

OBJECT_SIZE = .05
OBJECT_CENTER = (.24, .155, .42)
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


class ClaySession:
    """UI 与独立窗口共享的泥坯、工具架和方块交互状态。"""

    def __init__(self, table_top=.18, grab_radius=.08, object_center=None):
        self.table_top = float(table_top)
        self.clay = BooleanClay(
            radial_segments=144,
            height_segments=72,
            cap_segments=24,
        )
        pose = clay_studio_pose(self.clay, table_top)
        self.clay.set_pose(pose)
        self.initial_pose = pose.copy()
        self.running = True
        self.radius_m = .005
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
        self.initial_object_T = np.eye(4)
        self.initial_object_T[:3, 3] = (
            OBJECT_CENTER if object_center is None else object_center
        )
        self.object_T = self.initial_object_T.copy()
        self.manipulator = Manipulator(grab_radius=self.grab_radius)
        self.falling = FallingObject(
            table_top=self.table_top,
            table_x=(-.36, .36),
            table_z=(.30, .80),
        )
        self.object_grabbed = False
        self.object_near = False
        self.object_pinch_distance_m = None
        self.primary_hand_slot = None
        self.demo_cube_held = False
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
        self.manipulator.grab_radius = self.grab_radius

    def _reset_object(self):
        self.object_T = self.initial_object_T.copy()
        self.manipulator.reset()
        self.falling.reset()
        self.object_grabbed = False
        self.object_near = False
        self.object_pinch_distance_m = None
        self.primary_hand_slot = None
        self.demo_cube_held = False

    def demo_cube(self):
        """无相机时演示抓取和释放，使用同一重力与地面约束。"""
        if not self.running:
            self.message = "已暂停；开始后才能演示抓取"
            return
        if self.demo_cube_held:
            self.demo_cube_held = False
            self.object_grabbed = False
            self.message = "已释放方块；重力会把它放回桌面"
            return
        self.manipulator.reset()
        self.falling.reset()
        self.object_T = self.initial_object_T.copy()
        self.object_T[:3, 3] += np.array([0.0, -.075, -.025])
        self.object_grabbed = True
        self.object_near = False
        self.demo_cube_held = True
        self.primary_hand_slot = -1
        self.falling.active = True
        self.message = "已抓起方块；再次点击可释放并观察掉落"

    def update_cube(self, hands, dt):
        """用真实手相对位姿更新方块抓取、移动和重力状态。"""
        if self.demo_cube_held:
            return
        candidates = [
            hand for hand in hands
            if hand.get("hand_T") is not None
               and np.asarray(hand["hand_T"]).shape == (4, 4)
               and np.isfinite(hand["hand_T"]).all()
        ]
        primary = None

        def distance_to_object(hand):
            point = hand.get("pinch_point")
            if point is None:
                return np.inf
            return float(np.linalg.norm(np.asarray(point) - self.object_T[:3, 3]))

        if self.manipulator.grabbed:
            if candidates:
                nearest = min(candidates, key=distance_to_object)
                if distance_to_object(nearest) <= max(self.grab_radius * 2.0, .12):
                    primary = nearest
        else:
            pinching = [hand for hand in candidates if hand.get("pinching")]
            if pinching:
                primary = min(pinching, key=distance_to_object)
            elif self.primary_hand_slot is not None:
                primary = next(
                    (hand for hand in candidates
                     if hand.get("slot") == self.primary_hand_slot),
                    None,
                )
            elif candidates:
                primary = candidates[0]

        if primary is not None:
            pinch_distance = distance_to_object(primary)
            self.object_T, self.object_grabbed = self.manipulator.update(
                np.asarray(primary["hand_T"], dtype=np.float64),
                bool(primary.get("pinching")),
                self.object_T,
                dt,
            )
            self.primary_hand_slot = primary.get("slot")
            self.object_pinch_distance_m = (
                pinch_distance if np.isfinite(pinch_distance) else None
            )
        else:
            self.object_T, self.object_grabbed = self.manipulator.update_missing(
                self.object_T, dt
            )
            self.object_pinch_distance_m = None
            if not self.object_grabbed:
                self.primary_hand_slot = None

        self.object_near = (
                not self.object_grabbed
                and self.object_pinch_distance_m is not None
                and self.object_pinch_distance_m < self.grab_radius
        )
        self.object_T = self.falling.update(
            self.object_T,
            self.object_grabbed,
            dt,
            OBJECT_SIZE / 2.0,
        )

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

        if last is None:
            cutter = trimesh.creation.icosphere(
                subdivisions=2, radius=cutter_radius
            )
            cutter.apply_translation(cut_point)
        else:
            if move < 0.0005:
                return False
            if move > 0.040:
                self.reset_boolean_stroke()
                return False
            cutter = trimesh.creation.capsule(
                height=move, radius=cutter_radius, count=[8, 8]
            )
            rotation = trimesh.geometry.align_vectors(
                [0.0, 0.0, 1.0], (cut_point - last) / move
            )
            cutter.apply_transform(rotation)
            cutter.apply_translation(last)

        cutter_manifold = BooleanClay.cutter_manifold(cutter)
        if cutter_manifold is None:
            return False
        try:
            self._boolean_cutter_union = (
                cutter_manifold
                if self._boolean_cutter_union is None
                else self._boolean_cutter_union + cutter_manifold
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

    def blade_touches_clay(
            self,
            blade_root_clay,
            tip_clay,
            tolerance_m=0.004,
            samples=33,
    ):
        """判定刀刃根点到刀尖的整条线段是否进入陶泥侧面接触范围。"""
        root = np.asarray(blade_root_clay, dtype=np.float64)
        tip = np.asarray(tip_clay, dtype=np.float64)
        tolerance = float(tolerance_m)
        if (root.shape != (3,) or tip.shape != (3,)
                or not np.isfinite(root).all() or not np.isfinite(tip).all()
                or not np.isfinite(tolerance) or tolerance < 0.0
                or not isinstance(samples, (int, np.integer)) or samples < 2):
            return False
        amount = np.linspace(0.0, 1.0, int(samples))[:, None]
        blade_line = root + amount * (tip - root)
        radial = np.linalg.norm(blade_line[:, [0, 2]], axis=1)
        in_height = np.abs(blade_line[:, 1]) < self.clay.height / 2
        return bool(np.any((radial <= self.clay.radius + tolerance) & in_height))

    def shave_line_at(
            self,
            start_blade_root_clay,
            start_tip_clay,
            end_blade_root_clay,
            end_tip_clay,
            cut_radius_m=0.0025,
            depth_m=0.0015,
            samples=33,
    ):
        """沿刀刃根点到刀尖的整条线及其运动扫掠面做布尔削除。"""
        if not self.running:
            return False
        start_root = np.asarray(start_blade_root_clay, dtype=np.float64)
        start_tip = np.asarray(start_tip_clay, dtype=np.float64)
        end_root = np.asarray(end_blade_root_clay, dtype=np.float64)
        end_tip = np.asarray(end_tip_clay, dtype=np.float64)
        cut_radius = float(cut_radius_m)
        depth = float(depth_m)
        if (start_root.shape != (3,) or start_tip.shape != (3,)
                or end_root.shape != (3,) or end_tip.shape != (3,)
                or not np.isfinite([start_root, start_tip, end_root, end_tip]).all()
                or not np.isfinite([cut_radius, depth]).all()
                or cut_radius <= 0.0 or depth <= 0.0
                or not isinstance(samples, (int, np.integer)) or samples < 2):
            return False

        cutter = self._blade_sweep_cutter(
            start_root,
            start_tip,
            end_root,
            end_tip,
            cut_radius,
            depth,
        )
        if cutter is None or not self.clay.subtract(cutter):
            return False
        self._boolean_cut_count += 1
        self.message = "宽刃刻刀正沿刀刃线削去陶泥表面"
        return True

    @staticmethod
    def _blade_sweep_cutter(
            start_root,
            start_tip,
            end_root,
            end_tip,
            cut_radius,
            depth,
    ):
        """构造包住上一帧与当前帧整条刀刃线的薄切削体。"""
        import trimesh

        points = np.asarray(
            [start_root, start_tip, end_root, end_tip],
            dtype=np.float64,
        )
        direction = points[1] - points[0]
        length = float(np.linalg.norm(direction))
        if length < 1e-9:
            return None
        x_axis = direction / length
        midpoint = points.mean(axis=0)

        # 刀刃线的厚度沿泥坯径向；这样线贴住表面时会向内削出一层。
        radial = midpoint - np.array([0.0, midpoint[1], 0.0])
        if np.linalg.norm(radial) < 1e-9:
            radial = np.array([0.0, 0.0, 1.0])
        y_axis = radial - float(radial @ x_axis) * x_axis
        if np.linalg.norm(y_axis) < 1e-9:
            fallback = np.cross(x_axis, np.array([0.0, 1.0, 0.0]))
            if np.linalg.norm(fallback) < 1e-9:
                fallback = np.cross(x_axis, np.array([1.0, 0.0, 0.0]))
            y_axis = fallback
        y_axis /= np.linalg.norm(y_axis)
        z_axis = np.cross(x_axis, y_axis)
        z_axis /= np.linalg.norm(z_axis)
        axes = np.vstack([x_axis, y_axis, z_axis])

        local_points = points @ axes.T
        low = local_points.min(axis=0)
        high = local_points.max(axis=0)
        center = (low + high) / 2.0
        margin = max(float(cut_radius), float(depth) * 0.5)
        extents = np.maximum(high - low + 2.0 * margin, 2.0 * margin)
        cutter = trimesh.creation.box(extents=extents)
        transform = np.eye(4)
        transform[:3, :3] = axes.T
        transform[:3, 3] = axes.T @ center
        cutter.apply_transform(transform)
        return cutter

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
            radius = self.clay.radius
            root = np.array([0.0, -.025, -radius])
            tip = np.array([0.0, .025, -radius])
            self.shave_line_at(
                root,
                tip,
                root,
                tip,
                cut_radius_m=.0025,
                depth_m=.0015,
            )
        elif kind == "reset":
            self.clay.reset()
            self.clay.set_pose(self.initial_pose)
            self.reset_boolean_stroke()
            self._boolean_cut_count = 0
            self._reset_object()
            self.hovered_tool = None
            self.selected_tool = None
            self.message = "已恢复初始泥坯、方块和工具状态"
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
        elif kind == "demo_cube":
            self.demo_cube()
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
            self.message = f"已选取{TOOL_LABELS[name]}，可继续抓取方块或点击「放回刻刀」"
        elif kind == "tool_release":
            self.selected_tool = None
            self.reset_boolean_stroke()
            self.message = "刻刀已放回工具架"
        elif kind == "reset_cube":
            self._reset_object()
            self.message = "方块已回到桌面初始位置"

    def snapshot(self):
        center = self.clay.pose_scene[:3, 3] * [1, -1, -1]
        return {"scene_kind": "clay", "running": self.running,
                "brush_radius_m": self.radius_m, "demo_depth_m": self.depth_m,
                "mesh_version": self.clay.version,
                "vertex_count": len(self.clay.vertices_local),
                "triangle_count": len(self.clay.triangles),
                "topology_version": self.clay.topology_version,
                "changed_vertices": int(self._boolean_cut_count),
                "boolean_clay": True,
                "boolean_cuts": int(self._boolean_cut_count),
                "hand_style": self.hand_style,
                "message": self.message, "hit": False, "sculpting": False,
                "object": {
                    "center_m": self.object_T[:3, 3].tolist(),
                    "pose_cam": self.object_T.tolist(),
                    "kind": "cube",
                    "grabbed": self.object_grabbed,
                    "near": self.object_near,
                    "gravity_active": self.falling.active,
                },
                "clay_center_m": center.tolist(),
                "grab_radius_m": self.grab_radius,
                "object_pinch_distance_m": self.object_pinch_distance_m,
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
        object_center=args.object_pos,
    )
    active_tool = None
    T_index_tool = None
    grabbing_hand_slot = None
    last_wide_root_clay = None
    last_wide_tip_clay = None
    knife_missing_frames = 0
    knife_on_clay = False
    clay_missing_frames = 0

    # 坐标变换矩阵：相机系转场景系
    M4 = np.diag([1.0, -1.0, -1.0, 1.0])
    M3 = np.diag([1.0, -1.0, -1.0])

    scene = source = landmarker = recorder = None
    selected_source = args.source
    error = ""
    hands, camera = [], None
    preview = None
    depth_enabled = False
    frames = 0
    started = last_publish = time.perf_counter()
    last_hand_update = started
    filters, fsms = [], []
    provider = depth_provider = None
    next_read = 0.0
    pinch_previous = [False, False]
    last_cube_update = time.perf_counter()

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
        scene = Scene(window_name="Unified Scene | T/U knives  C cube  R reset  Q quit",
                      clay=session.clay, width=args.width, height=args.height,
                      focus_distance=.5, look_at_y=args.table_top - session.clay.height / 2,
                      table_top=args.table_top, first_person=args.view == "first",
                      eye_distance=args.eye_distance, eye_height=args.eye_height,
                      show_box=True, show_tool_rack=True)
        scene.update_object(session.object_T, session.object_grabbed, session.object_near)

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

        def apply(action):
            if action.get("type") == "source":
                name = action.get("source")
                if name not in ("demo", "webcam", "orbbec", "replay"):
                    raise ValueError("未知输入源")
                release_active_tool()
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
            elif action.get("type") == "tool_release":
                release_active_tool()
                scene.select_tool(None)
                sync_tool_state()
                session.action(action, scene.first_person)
            else:
                session.action(action, scene.first_person)
                if action.get("type") == "reset":
                    release_active_tool()
                    scene.reset_tools()
                elif not session.running:
                    release_active_tool()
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
                               ("T", {"type": "tool_select", "tool": "knife"}),
                               ("H", {"type": "tool_hover", "tool": "knife"}),
                               ("Y", {"type": "tool_select", "tool": "wide_knife"}),
                               ("U", {"type": "tool_hover", "tool": "wide_knife"}),
                               ("G", {"type": "tool_release"}),
                               ("C", {"type": "demo_cube"})):
            scene.vis.register_key_callback(ord(letter), key(action))
        open_input(selected_source)
        print("统一场景已启动：T/H 细刻刀，Y/U 宽刃刻刀，G 放回，C 方块演示，"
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
                        hand_dt = max(now - last_hand_update, .001)
                        last_hand_update = now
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
            cube_dt = max(now - last_cube_update, .001)
            last_cube_update = now
            if session.running:
                session.update_cube(hands, cube_dt)

                left_hand = next((h for h in hands if h.get("handedness") == "left"), None)
                if left_hand and left_hand.get("fist", False):
                    angle = -1.5 * cube_dt  # 1.5 弧度/秒，如果觉得慢可以改大
                    session.action({"type": "turn", "angle": angle}, scene.first_person)
                    scene.update_clay()  # 立即刷新泥坯
                    if "左手握拳：泥坯旋转中" not in session.message:
                        session.message = "左手握拳：泥坯旋转中"
                else:
                    if "左手握拳：泥坯旋转中" in session.message:
                        session.message = "已停止旋转"

                tip_on_clay = False
                if scene.tool_rack is not None:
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
                            in_contact = session.blade_touches_clay(
                                p_root_clay,
                                p_tip_clay,
                            )
                        else:
                            # 接触判定：笔画内以起点表面为基准，表面被削低
                            # 不会把刀尖误判成“已经抬笔”。起笔允许 25 mm，
                            # 已经接触后放宽到 35 mm，便于连续刻多笔。
                            contact_limit = 0.035 if knife_on_clay else 0.025
                            in_contact = (
                                session.contact_distance(p_tip_clay)
                                <= contact_limit
                            )
                        tip_on_clay = bool(in_contact)
                        if in_contact:
                            if active_tool == "wide_knife":
                                previous_root = last_wide_root_clay
                                previous_tip = last_wide_tip_clay
                                if (previous_root is None or previous_tip is None
                                        or np.linalg.norm(p_root_clay - previous_root) > .12
                                        or np.linalg.norm(p_tip_clay - previous_tip) > .12):
                                    previous_root = p_root_clay
                                    previous_tip = p_tip_clay
                                shave_depth = .0012 if depth_enabled else .0018
                                if session.shave_line_at(
                                        previous_root,
                                        previous_tip,
                                        p_root_clay,
                                        p_tip_clay,
                                        cut_radius_m=.0025 if depth_enabled else .0035,
                                        depth_m=shave_depth * (cube_dt * 60),
                                ):
                                    scene.update_clay()
                                last_wide_root_clay = p_root_clay.copy()
                                last_wide_tip_clay = p_tip_clay.copy()
                                session.message = "宽刃刻刀正沿刀刃线削去陶泥表面"
                            else:
                                if session.carve_at(
                                        p_tip_clay,
                                        tool_dir_clay,
                                        radius=session.radius_m,
                                        depth=session.depth_m,
                                ):
                                    scene.update_clay()
                                last_wide_root_clay = None
                                last_wide_tip_clay = None
                        else:
                            last_wide_root_clay = None
                            last_wide_tip_clay = None
                            if active_tool == "wide_knife":
                                session.reset_boolean_stroke()

                    if active_tool is not None and pinching_hand is None:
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

            scene.update_object(
                session.object_T,
                session.object_grabbed,
                session.object_near,
            )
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
