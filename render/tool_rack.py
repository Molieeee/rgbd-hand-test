"""桌面工具架：细尖刻刀与宽刃刻刀的三维模型。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import open3d as o3d

WOOD_COLOR = np.array([0.42, 0.27, 0.15])
METAL_COLOR = np.array([0.76, 0.79, 0.83])
HOVER_COLOR = np.array([0.20, 0.85, 0.95])
SELECTED_COLOR = np.array([1.00, 0.70, 0.10])
NARROW_BLADE_WIDTH_M = 0.008
WIDE_BLADE_WIDTH_M = 0.024


def _extrude_profile(profile: list[tuple[float, float]], thickness: float):
    """把 XZ 平面上的闭合轮廓沿 +Y 挤出成封闭三角网格。"""
    profile = np.asarray(profile, dtype=np.float64)
    count = len(profile)
    vertices = []
    for y in (0.0, thickness):
        vertices.extend([[x, y, z] for x, z in profile])
    triangles = []
    for i in range(1, count - 1):
        triangles.append([count, count + i, count + i + 1])
        triangles.append([0, i + 1, i])
    for i in range(count):
        j = (i + 1) % count
        triangles.append([i, j, count + j])
        triangles.append([i, count + j, count + i])
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(vertices)),
        o3d.utility.Vector3iVector(np.asarray(triangles, dtype=np.int32)),
    )
    mesh.orient_triangles()
    mesh.compute_vertex_normals()
    return mesh


def _cylinder(radius, height, center):
    mesh = o3d.geometry.TriangleMesh.create_cylinder(
        radius, height, resolution=24, split=4
    )
    mesh.rotate(
        o3d.geometry.get_rotation_matrix_from_xyz((0.0, np.pi / 2.0, 0.0)),
        center=(0.0, 0.0, 0.0),
    )
    mesh.translate(np.asarray(center, dtype=np.float64))
    mesh.compute_vertex_normals()
    return mesh


def _paint(mesh, color):
    mesh.paint_uniform_color(np.asarray(color, dtype=np.float64))
    return mesh


def _knife_handle_mesh():
    """两把刻刀共用的木柄与金属夹头。"""
    handle = _paint(
        _cylinder(0.0080, 0.095, (-0.0725, 0.0080, 0.0)), WOOD_COLOR
    )
    butt = o3d.geometry.TriangleMesh.create_sphere(0.0080, resolution=16)
    butt.translate(np.array([-0.120, 0.0080, 0.0]))
    _paint(butt, WOOD_COLOR)
    collar = _paint(
        _cylinder(0.0085, 0.012, (-0.019, 0.0085, 0.0)), METAL_COLOR
    )
    collet = _paint(
        _cylinder(0.0065, 0.010, (-0.008, 0.0080, 0.0)), METAL_COLOR
    )
    tip = _paint(
        _cylinder(0.0038, 0.004, (-0.001, 0.0080, 0.0)), METAL_COLOR
    )
    mesh = handle + butt + collar + collet + tip
    mesh.compute_vertex_normals()
    return mesh


def _knife_mesh():
    """笔刀式细尖刻刀：细长刀片。"""
    blade = _extrude_profile(
        [(0.001, -0.0040), (0.022, -0.0040), (0.032, -0.0010),
         (0.037, 0.0000), (0.030, 0.0040), (0.001, 0.0040)],
        0.0015,
    )
    blade.translate(np.array([0.0, 0.0080 - 0.00075, 0.0]))
    _paint(blade, METAL_COLOR)
    mesh = _knife_handle_mesh() + blade
    mesh.compute_vertex_normals()
    return mesh


def _wide_knife_mesh():
    """宽刃刻刀：更宽、更薄的平直刀刃，适合沿轨迹刮削。"""
    blade = _extrude_profile(
        [(0.001, -0.0120), (0.021, -0.0120), (0.034, -0.0090),
         (0.046, -0.0030), (0.050, 0.0000), (0.046, 0.0030),
         (0.034, 0.0090), (0.021, 0.0120), (0.001, 0.0120)],
        0.0010,
    )
    blade.translate(np.array([0.0, 0.0080 - 0.00050, 0.0]))
    _paint(blade, METAL_COLOR)
    mesh = _knife_handle_mesh() + blade
    mesh.compute_vertex_normals()
    return mesh


@dataclass
class Tool:
    name: str
    label: str
    mesh: o3d.geometry.TriangleMesh
    grab_point: np.ndarray
    home: np.ndarray
    center: np.ndarray
    raw_vertices: np.ndarray  # 新增：未变换前的原始顶点
    T0: np.ndarray            # 新增：初始位姿矩阵
    blade_root_local: np.ndarray
    tip_local: np.ndarray
    blade_width_m: float


class ToolRack:
    """场景内的工具，支持悬停高亮、捏合选取和动态跟随。"""

    def __init__(
        self,
        vis: o3d.visualization.Visualizer,
        table_top: float = 0.18,
        table_center_z: float = 0.55,
        mat_offset_z: float = 0.08,
    ):
        self.vis = vis
        self.top_y = -float(table_top)
        self.mat_z = -float(table_center_z) - float(mat_offset_z)
        self._added = False
        self._selected: str | None = None
        self._hover: str | None = None
        self._rings: dict[str, o3d.geometry.TriangleMesh] = {}
        self._ring_added: dict[str, bool] = {}
        self._ring_color: dict[str, np.ndarray | None] = {}
        self.tools: dict[str, Tool] = {}

    # ---- 构建 ---------------------------------------------------------

    def _build(self) -> None:
        # 移除了垫子，刻刀直接放置在场景中
        base_y = self.top_y + 0.15
        specs = [
            # 两把刀共用抓取方式；宽刃刀位于原刻刀下方 10 cm。
            ("knife", "刻刀", _knife_mesh(), -0.15, 0.1, 0.0,
             np.array([0.001, 0.0080, 0.0]),
             np.array([0.037, 0.0080, 0.0]), NARROW_BLADE_WIDTH_M),
            ("wide_knife", "宽刃刻刀", _wide_knife_mesh(), -0.15, 0.2, 0.0,
             np.array([0.001, 0.0080, 0.0]),
             np.array([0.050, 0.0080, 0.0]), WIDE_BLADE_WIDTH_M),
        ]
        for (name, label, mesh, x, z, yaw, blade_root_local,
             tip_local, blade_width) in specs:
            home = np.array([x, base_y, self.mat_z + z], dtype=np.float64)
            rotation = o3d.geometry.get_rotation_matrix_from_xyz((0.0, yaw, 0.0))

            # 保存未变换的原始顶点
            raw_vertices = np.asarray(mesh.vertices).copy()

            mesh.rotate(rotation, center=(0.0, 0.0, 0.0))
            mesh.translate(home)
            mesh.compute_vertex_normals()

            grab_local = np.array([-0.060, 0.020, 0.0], dtype=np.float64)
            grab_point = rotation @ grab_local + home
            center = np.asarray(mesh.get_center(), dtype=np.float64)

            # 构造初始矩阵 T0
            T0 = np.eye(4)
            T0[:3, :3] = rotation
            T0[:3, 3] = home

            self.tools[name] = Tool(
                name, label, mesh, grab_point, home, center, raw_vertices, T0,
                blade_root_local, tip_local, float(blade_width),
            )

    def add(self) -> None:
        if self._added:
            return
        self._build()
        # 只添加刻刀，不再添加垫子和边框
        for tool in self.tools.values():
            self.vis.add_geometry(tool.mesh, reset_bounding_box=False)
        self._added = True

    # ---- 交互 ---------------------------------------------------------

    @property
    def selected(self) -> str | None:
        return self._selected

    @property
    def hovered(self) -> str | None:
        return self._hover

    def tool_positions(self) -> dict[str, np.ndarray]:
        return {name: tool.grab_point.copy() for name, tool in self.tools.items()}

    def pick(self, point_scene: np.ndarray, max_distance: float = 0.080) -> str | None:
        point = np.asarray(point_scene, dtype=np.float64)
        if point.shape != (3,) or not np.isfinite(point).all():
            return None
        best = None
        best_distance = float(max_distance)
        for name, tool in self.tools.items():
            distance = float(np.linalg.norm(point - tool.grab_point))
            if distance <= best_distance:
                best_distance = distance
                best = name
        return best

    def _ring_for(self, name: str) -> o3d.geometry.TriangleMesh:
        if name not in self._rings:
            tool = self.tools[name]
            ring = o3d.geometry.TriangleMesh.create_torus(
                torus_radius=0.034,
                tube_radius=0.0016,
                radial_resolution=10,
                tubular_resolution=32,
            )
            ring.rotate(
                o3d.geometry.get_rotation_matrix_from_xyz((np.pi / 2.0, 0.0, 0.0)),
                center=(0.0, 0.0, 0.0),
            )
            ring.translate(np.array([tool.center[0], self.top_y + 0.005, tool.center[2]]))
            ring.compute_vertex_normals()
            self._rings[name] = ring
            self._ring_added[name] = False
            self._ring_color[name] = None
        return self._rings[name]

    def _refresh_rings(self) -> None:
        for name in self.tools:
            color = None
            if name == self._selected:
                color = SELECTED_COLOR
            elif name == self._hover:
                color = HOVER_COLOR
            ring = self._ring_for(name)
            if color is None:
                if self._ring_added[name]:
                    self.vis.remove_geometry(ring, reset_bounding_box=False)
                    self._ring_added[name] = False
                continue
            if not self._ring_added[name]:
                self.vis.add_geometry(ring, reset_bounding_box=False)
                self._ring_added[name] = True
                self._ring_color[name] = None
            if self._ring_color[name] is None or not np.allclose(
                self._ring_color[name], color
            ):
                ring.paint_uniform_color(color)
                self.vis.update_geometry(ring)
                self._ring_color[name] = np.array(color, dtype=np.float64)

    def set_pointer(self, point_scene: np.ndarray | None) -> str | None:
        hover = None if point_scene is None else self.pick(point_scene)
        if hover != self._hover:
            self._hover = hover
            self._refresh_rings()
        return hover

    def select(self, name: str | None) -> str | None:
        if name is not None and name not in self.tools:
            raise ValueError(f"unknown tool: {name!r}")
        if name != self._selected:
            self._selected = name
            self._refresh_rings()
        return self._selected

    def release(self) -> None:
        self.select(None)

    def reset(self) -> None:
        self.release()
        self._hover = None
        for name, tool in self.tools.items():
            self.set_pose(name, tool.T0)
        self._refresh_rings()

    def set_pose(self, name: str, T: np.ndarray) -> None:
        """根据给定的 4x4 场景坐标变换矩阵更新工具位姿"""
        tool = self.tools[name]
        v = tool.raw_vertices @ T[:3, :3].T + T[:3, 3]
        tool.mesh.vertices = o3d.utility.Vector3dVector(v)
        tool.mesh.compute_vertex_normals()
        self.vis.update_geometry(tool.mesh)


__all__ = ["Tool", "ToolRack"]
