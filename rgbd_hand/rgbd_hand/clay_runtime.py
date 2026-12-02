"""泥坯后端：在创建 Open3D 窗口的进程内维护网格与输入源。"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from clay_demo import demo_dent
from interaction import FlattenController
from render import ClayMesh, Scene
from render.scene import to_scene
from render.studio import clay_studio_pose


def preview_frame(image, previous=None):
    """最小化窗口可能返回空帧或纯背景，保留上一张有效画面。"""
    image = np.asarray(image)
    valid = (image.ndim == 3 and image.shape[0] > 16 and image.shape[1] > 16
             and image.shape[2] == 3 and np.isfinite(image[::16, ::16]).all()
             and np.max(np.std(image[::16, ::16], axis=(0, 1))) > .003)
    return (np.clip(image * 255, 0, 255).astype(np.uint8) if valid else previous), not valid


class ClaySession:
    """UI 与独立窗口共享的状态；固定凹坑仅用于显示联调。"""
    def __init__(self, table_top=.18):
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

    def _update_brush_settings(self, action):
        radius = float(action.get("brush_radius_m", self.radius_m))
        depth = float(action.get("demo_depth_m", self.depth_m))
        strength = float(action.get("flatten_strength", self.flatten_strength))
        if not np.isfinite([radius, depth, strength]).all():
            raise ValueError("笔刷参数必须为有限数值")
        self.radius_m = float(np.clip(radius, .01, .07))
        self.depth_m = float(np.clip(depth, .001, .03))
        self.flatten_strength = float(np.clip(strength, .05, 1.0))
        self.flatten_controller.set_radius(self.radius_m)
        self.flatten_controller.set_strength(self.flatten_strength)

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
        vertices = self.clay.initial_vertices
        center = np.array([0.0, 0.0, sign * self.clay.radius])
        delta = vertices - center
        distance = np.linalg.norm(delta, axis=1)
        radius = max(self.radius_m * 1.35, .035)
        weight = np.maximum(0.0, 1.0 - (distance / radius) ** 2) ** 2
        selected = np.zeros(len(vertices), dtype=bool)
        selected[self.clay.side_vertex_indices] = True
        selected &= sign * vertices[:, 2] > 0
        amplitude = min(self.depth_m * .45, .008)
        vertices[selected, 2] -= sign * amplitude * weight[selected]
        self.clay.set_vertices(vertices)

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

    def action(self, action, first_person=True):
        kind = action.get("type")
        if kind in ("start", "pause"):
            self.running = kind == "start"
            if not self.running:
                self.flatten_controller.reset()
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
            self.flatten_controller.reset()
            self.clay.reset()
            self.clay.set_pose(self.initial_pose)
            self.message = "已恢复初始圆柱和位姿"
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
                "object": {"center_m": center.tolist(), "kind": "clay"}}


def run_clay(args, publish=None, poll_actions=None, should_stop=None):
    """单独运行或由工作台子进程调用；publish/poll_actions 均为非阻塞接口。"""
    session = ClaySession(args.table_top)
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
            from perception import EMAFilter, HandLandmarkerWrapper, WebcamHand3D
            from interaction import GestureFSM
            config = SimpleNamespace(**vars(args))
            config.source = name
            source = build_source(config)
            landmarker = HandLandmarkerWrapper(model_path=args.model)
            recorder = Recorder(args.record) if args.record else None
            provider = WebcamHand3D(anchor_z=.5, aspect=args.width / args.height)
            depth_provider = None
            filters = [EMAFilter(alpha=args.ema) for _ in range(2)]
            fsms = [GestureFSM() for _ in range(2)]
        except (Exception, SystemExit) as exc:
            close_input()
            error = f"输入源 {name} 启动失败：{exc}"
            print(error, flush=True)

    try:
        scene = Scene(window_name="Clay Scene | D: demo dent  R: reset  V: view  Q: quit",
                      clay=session.clay, width=args.width, height=args.height,
                      focus_distance=.5, look_at_y=args.table_top - session.clay.height / 2,
                      table_top=args.table_top, first_person=args.view == "first",
                      eye_distance=args.eye_distance, eye_height=args.eye_height)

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
            else:
                session.action(action, scene.first_person)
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
                               ("F", {"type": "turn", "angle": .15})):
            scene.vis.register_key_callback(ord(letter), key(action))
        open_input(selected_source)
        print("泥坯场景已启动：四指并拢+拇指外张抹平，D 凹坑，S 抹平演示，R 复位，A/F 转动，V 视角，Q 退出", flush=True)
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
                        hands = []
                        for i, (landmarks, world) in enumerate(zip(
                                result.hand_landmarks, result.hand_world_landmarks)):
                            if i >= len(filters):
                                break
                            points = filters[i].update(current_provider.to_camera3d(
                                landmarks, world, frame.depth, frame.K))
                            state = fsms[i].update(points)
                            categories = getattr(result, "handedness", ()) or ()
                            label = "right"
                            if i < len(categories) and categories[i]:
                                best = max(categories[i], key=lambda c: getattr(c, "score", 0))
                                label = str(getattr(best, "category_name", "right")).lower()
                            hands.append({"slot": i, "points_3d_m": points,
                                          "handedness": label,
                                          "pinching": state.pinching, "open_palm": state.open_palm,
                                          "fist": state.fist, "flattening": state.flattening,
                                          "pinch_ratio": state.pinch_ratio,
                                          "flatten_point": state.flatten_point,
                                          "flatten_normal": state.flatten_normal,
                                          "flatten_finger_gap_ratio": state.flatten_finger_gap_ratio,
                                          "flatten_thumb_gap_ratio": state.flatten_thumb_gap_ratio})
                        for i in range(len(hands), len(filters)):
                            filters[i].reset()
                            fsms[i].reset()
                        hand_dt = max(now - last_hand_update, .001)
                        last_hand_update = now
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
                        for landmarks, hand in zip(result.hand_landmarks, hands):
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
            scene.set_hand_style(session.hand_style)
            scene.update_hands([h["points_3d_m"] for h in hands] if session.skeleton else [],
                               [h["pinching"] for h in hands] if session.skeleton else [],
                               [h.get("handedness", "right") for h in hands]
                               if session.skeleton else [],
                               [h.get("flattening", False) for h in hands]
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
