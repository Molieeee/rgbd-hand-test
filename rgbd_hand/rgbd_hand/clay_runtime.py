"""泥坯后端：在创建 Open3D 窗口的进程内维护网格与输入源。"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from clay_demo import demo_dent
from interaction import FallingObject, FlattenController, Manipulator
from render import ClayMesh, Scene
from render.scene import to_scene
from render.studio import clay_studio_pose

OBJECT_SIZE = .05
OBJECT_CENTER = (.24, .155, .42)
TOOL_LABELS = {"knife": "刻刀"}


def get_index_T(pts):
    p0, p5, p6, p7, p9 = pts[0], pts[5], pts[6], pts[7], pts[9]

    # X轴：指向指尖方向
    x_axis = p7 - p6
    x_axis /= np.linalg.norm(x_axis)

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
        self.clay = ClayMesh(edge_rounding=.004)
        pose = clay_studio_pose(self.clay, table_top)
        self.clay.set_pose(pose)
        self.initial_pose = pose.copy()
        self.running = True
        self.radius_m = .04875
        self.depth_m = .022
        self.flatten_strength = .85
        self.skeleton = True
        self.hand_style = "solid"
        self.demo_pinching = False
        self.grid = False
        self.flatten_controller = FlattenController(
            self.clay,
            radius_m=self.radius_m,
            strength=self.flatten_strength,
        )
        self.flattening = False
        self.flatten_active = False
        self.flatten_contact_distance_m = None
        self.flatten_stroke_id = 0
        self.message = "拖动观察泥坯，或点击下方「演示凹坑」体验形状变化。"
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
        strength = float(action.get("flatten_strength", self.flatten_strength))
        grab_radius = float(action.get("grab_radius_m", self.grab_radius))
        if not np.isfinite([radius, depth, strength, grab_radius]).all():
            raise ValueError("笔刷参数必须为有限数值")
        self.radius_m = float(np.clip(radius, .01, .07))
        self.depth_m = float(np.clip(depth, .001, .03))
        self.flatten_strength = float(np.clip(strength, .05, 1.0))
        self.grab_radius = float(np.clip(grab_radius, .03, .15))
        self.flatten_controller.set_radius(self.radius_m)
        self.flatten_controller.set_strength(self.flatten_strength)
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

    def _end_flatten_stroke(self):
        self.flatten_controller.reset()
        self.flattening = False
        self.flatten_active = False
        self.flatten_contact_distance_m = None
        self.flatten_stroke_id = 0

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

    def apply_flatten(self, contact_scene, palm_normal_scene, dt):
        """把一帧抹平手势交给控制器；无接触时结束当前笔画。"""
        result = self.flatten_controller.apply(contact_scene, palm_normal_scene, dt)
        self.flattening = contact_scene is not None
        self.flatten_active = result.active
        self.flatten_contact_distance_m = (
            result.contact_distance_m if np.isfinite(result.contact_distance_m) else None
        )
        self.flatten_stroke_id = result.stroke_id
        if result.active:
            self.message = "抹平中：保持四指并拢、拇指外张，贴着泥坯缓慢移动。"
        elif contact_scene is not None:
            self.message = "已识别抹平手势；请再靠近泥坯表面。"
        return result

    def demo_flatten(self, first_person=True):
        """无相机演示：先制造两处低起伏，再用同一抹平笔刷压平。"""
        sign = -1 if first_person else 1
        vertices = self.clay.initial_vertices.copy()
        center = np.array([0.0, 0.0, sign * self.clay.radius])
        delta = vertices - center
        distance = np.linalg.norm(delta, axis=1)
        radius = max(self.radius_m * 1.35, .035)
        weight = np.maximum(0.0, 1.0 - (distance / radius) ** 2) ** 2
        selected = np.zeros(len(vertices), dtype=bool)
        selected[self.clay.side_vertex_indices] = True
        selected &= sign * vertices[:, 2] > 0
        amplitude = min(self.depth_m * .45, .008)

        pose = self.clay.pose_scene
        normal = np.array([0.0, 0.0, sign], dtype=np.float64)
        contact = pose[:3, :3] @ center + pose[:3, 3]
        palm_normal = pose[:3, :3] @ normal
        for _ in range(6):
            result = self.flatten_controller.apply(contact, palm_normal, 1 / 15)
            if not result.active:
                break
        self.flatten_controller.reset()
        self.flattening = False
        self.flatten_active = False
        self.flatten_contact_distance_m = None
        self.flatten_stroke_id = 0
        self.message = "已演示一次抹平：低起伏沿接触面被逐步压平。"

    def carve_at(self, tip_clay, knife_dir_clay, radius=0.015, depth=0.002):
        """在粘土局部坐标系下，用球形笔刷削去表面顶点"""
        if not self.running:
            return False

        vertices = self.clay.vertices_local.copy()
        # 1. 计算每个顶点相对于刀尖的向量
        v = vertices - tip_clay

        # 2. 计算顶点在刀柄方向上的投影长度（判断是在刀尖前方还是后方）
        proj = np.dot(v, knife_dir_clay)

        # 3. 计算顶点到刀柄中心线的垂直距离
        dist_perp = np.linalg.norm(v - proj[:, None] * knife_dir_clay, axis=1)

        # 4. 判定条件：垂直距离小于半径，且投影在刀尖附近（后方 1cm 到 前方 3cm 的圆柱体内）
        mask = (dist_perp < radius) & (proj > -0.01) & (proj < 0.03)

        # 限制在侧表面（保护上下端面）
        mask &= np.abs(vertices[:, 1]) < self.clay.height / 2 - 1e-4

        if not np.any(mask):
            return False

        # 5. 权重：离刀柄中心线越近，削得越深
        weight = np.maximum(0.0, 1.0 - (dist_perp[mask] / radius) ** 2) ** 2

        # 6. 计算向内推的方向（保持指向圆柱中心轴，防止网格撕裂）
        dir_x = -vertices[mask, 0]
        dir_z = -vertices[mask, 2]
        dist_xz = np.sqrt(dir_x ** 2 + dir_z ** 2)
        dist_xz[dist_xz < 1e-6] = 1e-6

        # 更新顶点位置
        vertices[mask, 0] += (dir_x / dist_xz) * depth * weight
        vertices[mask, 2] += (dir_z / dist_xz) * depth * weight

        self.clay.set_vertices(vertices)
        return True

    def action(self, action, first_person=True):
        kind = action.get("type")
        if kind in ("start", "pause"):
            self.running = kind == "start"
            if not self.running:
                self._end_flatten_stroke()
        elif kind == "configure":
            style = action.get("hand_style", self.hand_style)
            if style not in ("solid", "skeleton"):
                raise ValueError("手部显示模式无效")
            self._update_brush_settings(action)
            self.skeleton = bool(action.get("skeleton", self.skeleton))
            self.hand_style = style
            self.grid = bool(action.get("grid", self.grid))
        elif kind == "dent":
            if not self.running:
                self.message = "已暂停；开始后才能放置演示凹坑"
                return
            self.flatten_controller.reset()
            self.clay.set_vertices(demo_dent(
                self.clay, -1 if first_person else 1,
                brush_radius=self.radius_m, depth=self.depth_m))
            self.message = "已放置固定演示凹坑；重复点击不累加"
        elif kind == "demo_flatten":
            if not self.running:
                self.message = "已暂停；开始后才能演示抹平"
                return
            self.flatten_controller.reset()
            self.demo_flatten(first_person)
        elif kind == "reset":
            self._end_flatten_stroke()
            self.clay.reset()
            self.clay.set_pose(self.initial_pose)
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
            self.message = "刻刀已放回工具架"
        elif kind == "reset_cube":
            self._reset_object()
            self.message = "方块已回到桌面初始位置"

    def snapshot(self):
        center = self.clay.pose_scene[:3, 3] * [1, -1, -1]
        changed = np.linalg.norm(self.clay.vertices_local - self.clay.initial_vertices, axis=1)
        contact_distance = self.flatten_contact_distance_m
        return {"scene_kind": "clay", "running": self.running,
                "brush_radius_m": self.radius_m, "demo_depth_m": self.depth_m,
                "flatten_strength": self.flatten_strength,
                "mesh_version": self.clay.version, "vertex_count": len(changed),
                "changed_vertices": int(np.count_nonzero(changed)),
                "hand_style": self.hand_style,
                "flattening": self.flattening, "flatten_active": self.flatten_active,
                "flatten_contact_distance_m": contact_distance,
                "flatten_stroke_id": self.flatten_stroke_id,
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
    knife_grabbed = False
    T_index_knife = None  # 记录刻刀相对食指的局部矩阵
    grabbing_hand_slot = None  # 记录是哪只手抓的刀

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
        scene = Scene(window_name="Unified Scene | D dent  S flatten  T tool  C cube  R reset  Q quit",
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

        def apply(action):
            if action.get("type") == "source":
                name = action.get("source")
                if name not in ("demo", "webcam", "orbbec", "replay"):
                    raise ValueError("未知输入源")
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
                scene.select_tool(None)
                sync_tool_state()
                session.action(action, scene.first_person)
            else:
                session.action(action, scene.first_person)
                if action.get("type") == "reset":
                    scene.reset_tools()
                scene.set_grid_visible(session.grid)
                scene.update_clay()

        def key(action):
            def callback(vis):
                apply(action)
                return False
            return callback

        for letter, action in (("D", {"type": "dent"}), ("S", {"type": "demo_flatten"}),
                               ("R", {"type": "reset"}),
                               ("V", {"type": "view"}), ("A", {"type": "turn", "angle": -.15}),
                               ("F", {"type": "turn", "angle": .15}),
                               ("T", {"type": "tool_select", "tool": "knife"}),
                               ("H", {"type": "tool_hover", "tool": "knife"}),
                               ("G", {"type": "tool_release"}),
                               ("C", {"type": "demo_cube"})):
            scene.vis.register_key_callback(ord(letter), key(action))
        open_input(selected_source)
        print("统一场景已启动：D 凹坑，S 抹平，T/H/G 工具架，C 方块演示，"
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
                points = demo_hand_points(session.demo_pinching)
                hands = [{"slot": 0, "points_3d_m": points, "synthetic": True,
                          "handedness": "right",
                          "pinching": session.demo_pinching, "open_palm": not session.demo_pinching,
                          "fist": False, "pinch_ratio": .25 if session.demo_pinching else .95}]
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
                                          "fist": state.fist, "flattening": state.flattening,
                                          "pinch_ratio": state.pinch_ratio,
                                          "pinch_point": state.pinch_point,
                                          "hand_T": state.hand_T,
                                          "flatten_point": state.flatten_point,
                                          "flatten_normal": state.flatten_normal,
                                          "flatten_finger_gap_ratio": state.flatten_finger_gap_ratio,
                                          "flatten_thumb_gap_ratio": state.flatten_thumb_gap_ratio})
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
                        flatten_candidates = []
                        for hand in hands:
                            contact = hand.get("flatten_point")
                            normal = hand.get("flatten_normal")
                            if hand.get("flattening") and contact is not None and normal is not None:
                                contact_scene = to_scene(np.asarray(contact))
                                normal_scene = to_scene(np.asarray(normal))
                                distance = float(np.linalg.norm(
                                    contact_scene - session.clay.pose_scene[:3, 3]))
                                flatten_candidates.append(
                                    (distance, contact_scene, normal_scene, hand["slot"]))
                        if session.running and flatten_candidates:
                            _, contact_scene, normal_scene, _ = min(
                                flatten_candidates, key=lambda item: item[0])
                            session.apply_flatten(contact_scene, normal_scene, hand_dt)
                        elif session.running:
                            session.apply_flatten(None, None, hand_dt)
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
                                flattening=hand["flattening"],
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
                    angle = 1.5 * cube_dt  # 1.5 弧度/秒，如果觉得慢可以改大
                    session.action({"type": "turn", "angle": angle}, scene.first_person)
                    scene.update_clay()  # 立即刷新泥坯
                    if "左手握拳：泥坯旋转中" not in session.message:
                        session.message = "左手握拳：泥坯旋转中"
                else:
                    if "左手握拳：泥坯旋转中" in session.message:
                        session.message = "已停止旋转"

                if scene.tool_rack is not None:
                    # 仅右手可绑定
                    pinching_hand = next(
                        (h for h in hands
                         if h.get("pinching") and h.get("handedness") == "right"),
                        None
                    )


                    if pinching_hand:
                        pinch_point = pinching_hand["pinch_point"]
                        knife_grab_scene = scene.tool_rack.tools["knife"].grab_point
                        knife_grab_cam = M3 @ knife_grab_scene

                        # 1. 抓取判定与相对位姿记录
                        if not knife_grabbed:
                            dist = np.linalg.norm(pinch_point - knife_grab_cam)
                            if dist < session.grab_radius:
                                knife_grabbed = True
                                grabbing_hand_slot = pinching_hand["slot"]

                                # 获取抓取瞬间的食指坐标系
                                T_index = get_index_T(pinching_hand["points_3d_m"])

                                # 获取刻刀的相机坐标系
                                T_scene = scene.tool_rack.tools["knife"].T0
                                T_knife_cam = np.eye(4)
                                T_knife_cam[:3, :3] = M3 @ T_scene[:3, :3] @ M3
                                T_knife_cam[:3, 3] = M3 @ T_scene[:3, 3]

                                # 记录刻刀相对食指的位姿
                                T_index_knife = np.linalg.inv(T_index) @ T_knife_cam
                                session.message = "已绑定至右手食指"

                        # 2. 跟随（实时更新食指坐标系并应用相对位姿）
                        if knife_grabbed:
                            T_index = get_index_T(pinching_hand["points_3d_m"])
                            T_knife_cam = T_index @ T_index_knife

                            T_scene = np.eye(4)
                            T_scene[:3, :3] = M3 @ T_knife_cam[:3, :3] @ M3
                            T_scene[:3, 3] = M3 @ T_knife_cam[:3, 3]

                            scene.tool_rack.set_pose("knife", T_scene)

                            p_tip_local = np.array([0.037, 0.008, 0.0])
                            # 计算刀尖在场景坐标系下的位置
                            p_tip_scene = T_scene[:3, :3] @ p_tip_local + T_scene[:3, 3]

                            # 【新增】计算刀柄的朝向 (刻刀模型的局部X轴就是刀尖指向)
                            knife_dir_local = np.array([1.0, 0.0, 0.0])
                            knife_dir_scene = T_scene[:3, :3] @ knife_dir_local

                            # 将刀尖和刀柄方向转到粘土自身局部坐标系
                            pose = session.clay.pose_scene
                            p_tip_clay = pose[:3, :3].T @ (p_tip_scene - pose[:3, 3])
                            knife_dir_clay = pose[:3, :3].T @ knife_dir_scene
                            knife_dir_clay /= np.linalg.norm(knife_dir_clay)  # 归一化

                            # 判定是否在圆柱体表面附近
                            r = np.linalg.norm(p_tip_clay[[0, 2]])
                            in_height = np.abs(p_tip_clay[1]) < session.clay.height / 2

                            # 稍微放宽点判定范围，确保刀身接触也能削
                            if r < session.clay.radius + 0.02 and in_height:
                                if depth_enabled:
                                    carve_radius = 0.005
                                    carve_depth = 0.001
                                else:
                                    carve_radius = 0.015
                                    carve_depth = 0.002

                                # 将朝向传进去
                                if session.carve_at(p_tip_clay, knife_dir_clay, radius=carve_radius,
                                                    depth=carve_depth * (cube_dt * 60)):
                                    scene.update_clay()

                    # 3. 松开判定
                    if knife_grabbed and (pinching_hand is None):
                        knife_grabbed = False
                        T_index_knife = None
                        grabbing_hand_slot = None
                        scene.tool_rack.set_pose("knife", scene.tool_rack.tools["knife"].T0)
                        session.message = "已松开刻刀，返回原位"

            scene.update_object(
                session.object_T,
                session.object_grabbed,
                session.object_near,
            )
            scene.set_hand_style(session.hand_style)
            active_hands = [
                h for h in hands
                if not (knife_grabbed and h["slot"] == grabbing_hand_slot)
            ]
            scene.update_hands([h["points_3d_m"] for h in active_hands] if session.skeleton else [],
                               [h["pinching"] for h in active_hands] if session.skeleton else [],
                               [h.get("handedness", "right") for h in active_hands]
                               if session.skeleton else [],
                               [h.get("flattening", False) for h in active_hands]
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
    return 0
