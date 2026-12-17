"""Open3D 三维场景。

相机坐标系 (x 右, y 下, z 前) 与场景坐标系 (x 右, y 上, z 朝观察者) 之间
用一个旋转矩阵转换：

    M = diag(1, -1, -1)

det(M) = +1，所以它同时也可以直接作用在旋转矩阵上。

场景包含手部骨架与桌面；默认显示抓取立方体，传入 clay 后显示可编辑泥坯。
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import open3d as o3d

from perception.hand3d import HAND_CONNECTIONS, INDEX_TIP, THUMB_TIP
from .clay_mesh import ClayMesh
from .studio import (add_studio, configure_studio_lighting,
                     STUDIO_TABLE_SIZE, STUDIO_TABLE_BACK_OFFSET)
from .hand_mesh import SolidHandVisual
from .tool_rack import ToolRack

SCENE_M = np.diag([1.0, -1.0, -1.0])

JOINT_COLOR = np.array([0.24, 0.72, 0.95])
WRIST_COLOR = np.array([0.95, 0.55, 0.15])
PINCH_COLOR = np.array([0.25, 0.95, 0.45])
LINE_COLOR = np.array([0.78, 0.84, 0.90])
OBJECT_COLOR = np.array([0.90, 0.35, 0.35])
OBJECT_NEAR_COLOR = np.array([0.95, 0.75, 0.25])
OBJECT_GRABBED_COLOR = np.array([0.35, 0.90, 0.50])
TABLE_COLOR = np.array([0.34, 0.28, 0.23])
GRID_COLOR = np.array([0.46, 0.40, 0.35])


def to_scene(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    return (SCENE_M @ points.reshape(-1, 3).T).T


class HandVisual:
    """一只手：骨架线 + 关节球。"""

    def __init__(self, vis: o3d.visualization.Visualizer, joint_radius: float = 0.009):
        zeros = np.zeros((21, 3))
        self.skeleton = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(zeros),
            lines=o3d.utility.Vector2iVector(HAND_CONNECTIONS),
        )
        self.skeleton.colors = o3d.utility.Vector3dVector(
            np.tile(LINE_COLOR, (len(HAND_CONNECTIONS), 1))
        )

        self.joints = [o3d.geometry.TriangleMesh.create_sphere(joint_radius, resolution=10)
                       for _ in range(21)]
        for i, joint in enumerate(self.joints):
            joint.paint_uniform_color(WRIST_COLOR if i == 0 else JOINT_COLOR)
            joint.compute_vertex_normals()

        self.vis = vis
        self._positions = zeros.copy()
        self._pinching = False
        self.added = False

    def add(self) -> None:
        if self.added:
            return
        self.vis.add_geometry(self.skeleton, reset_bounding_box=False)
        for joint in self.joints:
            self.vis.add_geometry(joint, reset_bounding_box=False)
        self.added = True

    def remove(self) -> None:
        if not self.added:
            return
        self.vis.remove_geometry(self.skeleton, reset_bounding_box=False)
        for joint in self.joints:
            self.vis.remove_geometry(joint, reset_bounding_box=False)
        self.added = False

    def update(
        self,
        points_cam: np.ndarray,
        pinching: bool,
    ) -> None:
        points = to_scene(points_cam)
        if points.shape != (21, 3):
            return

        self.skeleton.points = o3d.utility.Vector3dVector(points)

        for i, joint in enumerate(self.joints):
            delta = points[i] - self._positions[i]
            if np.any(delta):
                joint.translate(delta, relative=True)
            self._positions[i] = points[i]

        if pinching != self._pinching:
            self._pinching = pinching
            color = PINCH_COLOR if pinching else JOINT_COLOR
            for index, joint in enumerate(self.joints):
                joint.paint_uniform_color(WRIST_COLOR if index == 0 else color)

        self.vis.update_geometry(self.skeleton)
        for joint in self.joints:
            self.vis.update_geometry(joint)


class Scene:
    def __init__(
        self,
        window_name: str = "RGBD Hand - 3D Scene",
        width: int = 1280,
        height: int = 720,
        max_hands: int = 2,
        joint_radius: float = 0.009,
        object_size: float = 0.05,
        focus_distance: float = 0.5,
        first_person: bool = True,
        eye_distance: float = 0.50,
        eye_height: float = 0.30,
        look_at_y: float = 0.0,
        table_top: float = 0.18,
        table_size: tuple[float, float] = (0.9, 0.60),
        table_center_z: float = 0.55,
        hfov_deg: float = 60.0,
        clay: ClayMesh | None = None,
        show_box: bool | None = None,
        show_tool_rack: bool = False,
    ):
        self.width = int(width)
        self.height = int(height)
        self.focus_distance = float(focus_distance)
        self.first_person = bool(first_person)
        self.eye_distance = float(eye_distance)
        self.eye_height = float(eye_height)
        self.look_at_y = float(look_at_y)
        self.table_top = float(table_top)
        self.table_size = tuple(map(float, table_size))
        self.table_center_z = float(table_center_z)
        self.hfov_deg = float(hfov_deg)
        self.vis = o3d.visualization.VisualizerWithKeyCallback()
        if not self.vis.create_window(window_name=window_name, width=width, height=height):
            raise RuntimeError("Unable to create Open3D window")

        opt = self.vis.get_render_option()
        opt.background_color = np.array([0.08, 0.09, 0.12])
        opt.line_width = 3.0
        if clay is not None:
            configure_studio_lighting(opt)
            # Open3D 0.18 的 Python 枚举将顶点法线着色命名为 Color。
            opt.mesh_shade_option = o3d.visualization.MeshShadeOption.Color

        self._max_hands = max_hands
        self._joint_radius = joint_radius
        self.hand_style = "solid" if clay is not None else "skeleton"
        self.hands = [SolidHandVisual(self.vis) if self.hand_style == "solid" else HandVisual(self.vis, joint_radius)
                      for _ in range(max_hands)]

        self.clay = clay
        self.show_box = (clay is None) if show_box is None else bool(show_box)
        self.clay_visual = None
        self._clay_version = -1
        self._clay_shape_version = -1
        self._clay_topology_version = -1
        self._initial_clay_pose = None
        self.box = None
        if self.show_box:
            self.box = o3d.geometry.TriangleMesh.create_box(object_size, object_size, object_size)
            self.box.translate(-np.array([object_size / 2.0] * 3))
            self.box.paint_uniform_color(OBJECT_COLOR)
            self.box.compute_vertex_normals()
            self._box_vertices = np.asarray(self.box.vertices).copy()
            self._box_normals = np.asarray(self.box.vertex_normals).copy()
            self._object_grabbed = False
            self._object_near = False
            self._last_object_T: np.ndarray | None = None
            self.box.translate(np.array([0.0, 0.0, -self.focus_distance]), relative=True)
            self.vis.add_geometry(self.box, reset_bounding_box=True)
        if clay is not None:
            self._initial_clay_pose = clay.pose_scene
            self.clay_visual = clay.mesh_scene()
            self._clay_normals = np.asarray(clay.mesh_local().vertex_normals).copy()
            self._clay_version = clay.version
            self._clay_shape_version = clay.shape_version
            self._clay_topology_version = getattr(clay, "topology_version", 0)
            self.vis.add_geometry(self.clay_visual, reset_bounding_box=True)
        self._add_table()
        self.tool_rack = None
        if clay is not None and show_tool_rack:
            self.tool_rack = ToolRack(
                self.vis,
                table_top=self.table_top,
                table_center_z=self.table_center_z,
            )
            self.tool_rack.add()
        if clay is not None:
            self.set_grid_visible(False)
        self._frame_view()

    def _add_table(self) -> None:
        """桌面：一块薄板 + 顶面网格线，帮助判断高度。"""
        sx, sz = self.table_size
        center_z = self.table_center_z
        if self.clay is not None:
            sx, sz = STUDIO_TABLE_SIZE
            center_z = -self.clay.pose_scene[2, 3] - STUDIO_TABLE_BACK_OFFSET
        thickness = 0.02
        top_scene_y = -self.table_top
        center = np.array([0.0, top_scene_y - thickness / 2.0, -self.table_center_z])

        if self.clay is not None:
            self.studio_geometry = add_studio(self.vis, self.clay, self.table_top)
        else:
            slab = o3d.geometry.TriangleMesh.create_box(sx, thickness, sz)
            slab.translate(center - np.array([sx / 2.0, thickness / 2.0, sz / 2.0]))
            slab.paint_uniform_color(TABLE_COLOR)
            slab.compute_vertex_normals()
            self.vis.add_geometry(slab, reset_bounding_box=True)

        n = 6
        gx = np.linspace(-sx / 2.0, sx / 2.0, n)
        gz = np.linspace(-center_z - sz / 2.0, -center_z + sz / 2.0, n)
        y = top_scene_y + 0.001
        points, lines = [], []
        for z in gz:
            points.extend([[-sx / 2.0, y, z], [sx / 2.0, y, z]])
        for x in gx:
            points.extend([[x, y, -center_z - sz / 2.0],
                           [x, y, -center_z + sz / 2.0]])
        count = len(points) // 2
        lines = [[2 * i, 2 * i + 1] for i in range(count)]
        grid = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(np.asarray(points)),
            lines=o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32)),
        )
        grid.colors = o3d.utility.Vector3dVector(np.tile(GRID_COLOR, (len(lines), 1)))
        self.vis.add_geometry(grid, reset_bounding_box=False)
        self.grid = grid
        self._grid_visible = True

    def set_grid_visible(self, visible: bool) -> None:
        if bool(visible) == self._grid_visible:
            return
        if visible:
            self.vis.add_geometry(self.grid, reset_bounding_box=False)
        else:
            self.vis.remove_geometry(self.grid, reset_bounding_box=False)
        self._grid_visible = bool(visible)

    def _frame_view(self) -> None:
        """设置相机。

        first_person=True（默认）：相机放在手和物体靠近用户的一侧，
        朝屏幕方向看。这样看到的是“自己的手伸进屏幕”的第一人称视角：
        右手在画面右边，符合身体直觉，而且几何没有被镜像。

        first_person=False：相机在摄像头一侧，相当于第三人称（别人看你）。

        不能直接用 ViewControl.set_front/set_lookat/set_zoom：在当前 Open3D
        版本里它们会结合内部包围盒把相机推到很远的位置（画面全黑）。
        这里先用一个辅助包围盒让 Open3D 自己算出一个合法视角，再用
        PinholeCameraParameters 精确设置外参。
        """
        depth = self.focus_distance
        bounds = o3d.geometry.TriangleMesh.create_box(0.34, 0.34, 0.45)
        bounds.translate(np.array([-0.17, -0.17, -depth - 0.225]))
        self.vis.add_geometry(bounds, reset_bounding_box=True)
        self.vis.reset_view_point(True)
        self.vis.remove_geometry(bounds, reset_bounding_box=False)

        ctr = self.vis.get_view_control()
        params = ctr.convert_to_pinhole_camera_parameters()

        # Open3D 窗口默认竖直 FOV 是 60°（16:9 下水平约 91.5°），远大于
        # WebcamHand3D 假设的 60° 水平 FOV。不改的话，虚拟手的活动范围在
        # 画面里只占一半，看起来“手怎么动都够不到”。这里把 3D 视角的
        # 水平 FOV 也设成 60°，虚拟手和摄像头里的手移动幅度就一致了。
        fx = (self.width / 2.0) / np.tan(np.radians(self.hfov_deg) / 2.0)
        params.intrinsic.set_intrinsics(
            self.width, self.height, fx, fx,
            (self.width - 1) / 2.0, (self.height - 1) / 2.0,
        )

        # 视线对准方块中心（相机 y = look_at_y），而不是相机光轴平面。
        target = np.array([0.0, -self.look_at_y, -depth])
        if self.first_person:
            # 场景 z 轴与相机 z 轴相反：用户在 -z 一侧（更远离摄像头）。
            # 眼睛再抬高 eye_height，像人低头看自己的手和桌面。
            eye = target + np.array([0.0, self.eye_height, -self.eye_distance])
        else:
            eye = target + np.array([0.0, 0.0, 0.38])
        if self.clay is not None:
            # 将泥坯和转盘作为主角；只调整观察相机，不改变手部坐标。
            target = self.clay.pose_scene[:3, 3].copy()
            target[1] -= .135
            if self.first_person:
                eye = target + np.array([.025, self.eye_height * 1.30, -self.eye_distance * 1.90])
            else:
                eye = target + np.array([-.025, .23, .60])
        up = np.array([0.0, 1.0, 0.0])
        front = target - eye
        front /= np.linalg.norm(front)
        right = np.cross(front, up)
        right /= np.linalg.norm(right)
        down = np.cross(front, right)
        R = np.vstack([right, down, front])
        E = np.eye(4)
        E[:3, :3] = R
        E[:3, 3] = -R @ eye
        params.extrinsic = E
        # is_global=True 会跳过窗口尺寸检查；False 在部分 Open3D 版本上会失败。
        if not ctr.convert_from_pinhole_camera_parameters(params, True):
            ctr.convert_from_pinhole_camera_parameters(params, False)

    # ---- 手 --------------------------------------------------------------

    def update_hands(
        self,
        hands: Sequence[np.ndarray],
        pinching: Sequence[bool] | None = None,
        handedness: Sequence[str] | None = None,
    ) -> None:
        pinching = list(pinching) if pinching is not None else [False] * len(hands)
        handedness = list(handedness) if handedness is not None else ["right"] * len(hands)
        for i, visual in enumerate(self.hands):
            if i < len(hands) and hands[i] is not None:
                if np.asarray(hands[i]).shape != (21, 3) or not np.isfinite(hands[i]).all():
                    visual.remove()
                    continue
                is_pinching = bool(pinching[i]) if i < len(pinching) else False
                label = handedness[i] if i < len(handedness) else "right"
                if self.hand_style == "solid":
                    visual.update(
                        to_scene(hands[i]),
                        is_pinching,
                        label,
                    )
                else:
                    visual.add()
                    visual.update(hands[i], is_pinching)
            else:
                visual.remove()

    def set_hand_style(self, style):
        if style not in ("solid", "skeleton"):
            raise ValueError("hand style must be solid or skeleton")
        if style == self.hand_style:
            return
        for hand in self.hands:
            hand.remove()
        self.hand_style = style
        self.hands = [SolidHandVisual(self.vis) if style == "solid" else HandVisual(self.vis, self._joint_radius)
                      for _ in range(self._max_hands)]

    # ---- 物体 ------------------------------------------------------------

    def update_object(
        self, object_T_cam: np.ndarray, grabbed: bool = False, near: bool = False
    ) -> None:
        if self.box is None:
            return
        object_T_cam = np.asarray(object_T_cam, dtype=np.float64)
        if (
            self._last_object_T is not None
            and np.allclose(object_T_cam, self._last_object_T, atol=1e-6)
            and grabbed == self._object_grabbed
            and near == self._object_near
        ):
            return
        self._last_object_T = object_T_cam.copy()

        R = SCENE_M @ object_T_cam[:3, :3]
        t = SCENE_M @ object_T_cam[:3, 3]

        self.box.vertices = o3d.utility.Vector3dVector(
            self._box_vertices @ R.T + t
        )
        self.box.vertex_normals = o3d.utility.Vector3dVector(
            self._box_normals @ R.T
        )

        if grabbed != self._object_grabbed or near != self._object_near:
            self._object_grabbed = grabbed
            self._object_near = near
            if grabbed:
                color = OBJECT_GRABBED_COLOR
            elif near:
                color = OBJECT_NEAR_COLOR
            else:
                color = OBJECT_COLOR
            self.box.paint_uniform_color(color)

        self.vis.update_geometry(self.box)

    # ---- 工具架 ----------------------------------------------------------

    def set_tool_pointer(self, point_scene: np.ndarray | None) -> str | None:
        if self.tool_rack is None:
            return None
        return self.tool_rack.set_pointer(point_scene)

    def select_tool(self, name: str | None) -> str | None:
        if self.tool_rack is None:
            return None
        return self.tool_rack.select(name)

    def reset_tools(self) -> None:
        if self.tool_rack is not None:
            self.tool_rack.reset()

    # ---- 渲染 ------------------------------------------------------------

    def update_clay(self, vertices_local=None, pose_scene=None) -> None:
        """提交局部形状和/或场景位姿；同一显示网格原地更新，不重置观察视角。

        D 可先 clay.set_vertices()，再调用 update_clay()。render() 也会同步。
        拾取方应在同步后使用 clay.mesh_scene() 与 clay.version。
        """
        if self.clay is None:
            raise RuntimeError("Scene was not created with a ClayMesh")
        if vertices_local is not None:
            self.clay.set_vertices(vertices_local)
        if pose_scene is not None:
            self.clay.set_pose(pose_scene)
        if self._clay_version == self.clay.version:
            return
        topology_version = getattr(
            self.clay, "topology_version", self._clay_topology_version
        )
        if topology_version != self._clay_topology_version:
            self.clay_visual.triangles = o3d.utility.Vector3iVector(
                np.asarray(self.clay.triangles, dtype=np.int32)
            )
            self._clay_topology_version = topology_version
            self._clay_shape_version = -1
        if self._clay_shape_version != self.clay.shape_version:
            self._clay_normals = np.asarray(self.clay.mesh_local().vertex_normals).copy()
            self._clay_shape_version = self.clay.shape_version
        pose = self.clay.pose_scene
        self.clay_visual.vertices = o3d.utility.Vector3dVector(
            self.clay.vertices_local @ pose[:3, :3].T + pose[:3, 3])
        self.clay_visual.vertex_normals = o3d.utility.Vector3dVector(
            self._clay_normals @ pose[:3, :3].T)
        if hasattr(self.clay, "color"):
            self.clay_visual.paint_uniform_color(
                np.asarray(self.clay.color, dtype=np.float64)
            )
        self.clay_visual.compute_triangle_normals()
        self.vis.update_geometry(self.clay_visual)
        self._clay_version = self.clay.version

    def reset_clay(self) -> None:
        if self.clay is None:
            raise RuntimeError("Scene was not created with a ClayMesh")
        self.clay.reset()
        self.clay.set_pose(self._initial_clay_pose)
        self.update_clay()

    def render(self) -> bool:
        if self.clay is not None:
            self.update_clay()
        if not self.vis.poll_events():
            return False
        self.vis.update_renderer()
        return True

    def close(self) -> None:
        self.vis.destroy_window()
