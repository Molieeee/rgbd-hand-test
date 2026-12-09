"""桌面工具架：刻刀/削刀/细节笔刀的三维模型原型。

这是雕刻交互的视觉原型，不修改 ``render/scene.py``。工具放在泥坯前方
的垫子上，坐标全部是 Open3D 场景坐标（米）。E 接入手部后，把捏合点
转换到场景坐标，调用 ``ToolRack.pick()`` / ``set_pointer()`` 即可：

    rack = ToolRack(scene.vis, table_top=0.18, table_center_z=0.55)
    rack.add()
    name = rack.pick(pinch_point_scene)       # 悬停/捏合点
    rack.set_pointer(pinch_point_scene)       # 手指指向时高亮
    rack.select(name)                         # 捏合拿取
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import open3d as o3d

MAT_COLOR = np.array([0.16, 0.17, 0.20])
MAT_EDGE_COLOR = np.array([0.35, 0.55, 0.65])
WOOD_COLOR = np.array([0.42, 0.27, 0.15])
METAL_COLOR = np.array([0.76, 0.79, 0.83])
HOVER_COLOR = np.array([0.20, 0.85, 0.95])
SELECTED_COLOR = np.array([1.00, 0.70, 0.10])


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


def _box(size, center):
    mesh = o3d.geometry.TriangleMesh.create_box(*size)
    mesh.translate(np.asarray(center) - np.asarray(size) / 2.0)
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


def _rough_mesh():
    """削刀：粗一点的木柄 + 宽而短的平口刀身，用于大面积去料。"""
    handle = _paint(
        _cylinder(0.0095, 0.085, (-0.0675, 0.0095, 0.0)), WOOD_COLOR
    )
    butt = o3d.geometry.TriangleMesh.create_sphere(0.0095, resolution=16)
    butt.translate(np.array([-0.110, 0.0095, 0.0]))
    _paint(butt, WOOD_COLOR)
    collar = _paint(
        _cylinder(0.0098, 0.012, (-0.019, 0.0098, 0.0)), METAL_COLOR
    )
    neck = _paint(
        _cylinder(0.0055, 0.014, (-0.006, 0.0095, 0.0)), METAL_COLOR
    )
    blade = _extrude_profile(
        [(0.001, -0.011), (0.050, -0.011), (0.060, 0.0),
         (0.052, 0.011), (0.001, 0.011)],
        0.003,
    )
    blade.translate(np.array([0.0, 0.0080, 0.0]))
    _paint(blade, METAL_COLOR)
    mesh = handle + butt + collar + neck + blade
    mesh.compute_vertex_normals()
    return mesh


def _knife_mesh():
    """笔刀式刻刀：细长木柄 + 银色夹头 + 细长刀片。"""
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
    # 细长 #11 式刀片：厚度中线对齐手柄圆柱轴线，宽度也以轴线为中心。
    blade = _extrude_profile(
        [(0.001, -0.0040), (0.022, -0.0040), (0.032, -0.0010),
         (0.037, 0.0000), (0.030, 0.0040), (0.001, 0.0040)],
        0.0015,
    )
    blade.translate(np.array([0.0, 0.0080 - 0.00075, 0.0]))
    _paint(blade, METAL_COLOR)
    mesh = handle + butt + collar + collet + tip + blade
    mesh.compute_vertex_normals()
    return mesh


def _detail_mesh():
    """细节笔刀：更细更短的木柄 + 针状小刀尖。"""
    handle = _paint(
        _cylinder(0.0056, 0.070, (-0.0500, 0.0056, 0.0)), WOOD_COLOR
    )
    butt = o3d.geometry.TriangleMesh.create_sphere(0.0056, resolution=16)
    butt.translate(np.array([-0.0850, 0.0056, 0.0]))
    _paint(butt, WOOD_COLOR)
    collar = _paint(
        _cylinder(0.0062, 0.010, (-0.0110, 0.0062, 0.0)), METAL_COLOR
    )
    collet = _paint(
        _cylinder(0.0042, 0.008, (-0.0025, 0.0056, 0.0)), METAL_COLOR
    )
    blade = _extrude_profile(
        [(0.001, -0.0022), (0.014, -0.0014), (0.024, 0.0),
         (0.014, 0.0014), (0.001, 0.0022)],
        0.0012,
    )
    blade.translate(np.array([0.0, 0.0056 - 0.0006, 0.0]))
    _paint(blade, METAL_COLOR)
    mesh = handle + butt + collar + collet + blade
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
    home_center: np.ndarray
    local_mesh: o3d.geometry.TriangleMesh
    tip_local: np.ndarray


class ToolRack:
    """泥坯前方的一块工具垫；支持悬停高亮和捏合选取。"""

    def __init__(
        self,
        vis: o3d.visualization.Visualizer,
        table_top: float = 0.18,
        table_center_z: float = 0.55,
        mat_size: tuple[float, float] = (0.42, 0.11),
        mat_offset_z: float = 0.08,
    ):
        self.vis = vis
        self.top_y = -float(table_top)
        self.mat_z = -float(table_center_z) - float(mat_offset_z)
        self.mat_size = (float(mat_size[0]), float(mat_size[1]))
        self._added = False
        self._selected: str | None = None
        self._hover: str | None = None
        self._rings: dict[str, o3d.geometry.TriangleMesh] = {}
        self._ring_added: dict[str, bool] = {}
        self._ring_color: dict[str, np.ndarray | None] = {}
        self.tools: dict[str, Tool] = {}
        self._mat = None
        self._border = None
        self._held_name: str | None = None
        self._held_mesh: o3d.geometry.TriangleMesh | None = None
        self._held_vertices: np.ndarray | None = None
        self._held_normals: np.ndarray | None = None

    # ---- 构建 ---------------------------------------------------------

    def _build(self) -> None:
        width, depth = self.mat_size
        self._mat = _paint(
            _box((width, 0.004, depth),
                 (0.0, self.top_y + 0.002, self.mat_z)),
            MAT_COLOR,
        )
        y = self.top_y + 0.0045
        corners = np.array([
            [-width / 2.0, y, self.mat_z - depth / 2.0],
            [width / 2.0, y, self.mat_z - depth / 2.0],
            [width / 2.0, y, self.mat_z + depth / 2.0],
            [-width / 2.0, y, self.mat_z + depth / 2.0],
        ])
        self._border = o3d.geometry.LineSet(
            o3d.utility.Vector3dVector(corners),
            o3d.utility.Vector2iVector(
                np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int32)
            ),
        )
        self._border.colors = o3d.utility.Vector3dVector(
            np.tile(MAT_EDGE_COLOR, (4, 1))
        )

        # 工具底面比垫子高 2 mm，避免薄刀身与垫子顶面共面产生 z-fighting。
        base_y = self.top_y + 0.006
        specs = [
            ("knife", "刻刀", _knife_mesh(), -0.085, 0.010, 0.12,
             np.array([0.037, 0.0080, 0.0], dtype=np.float64)),
            # 削刀暂时停用，保留模型函数以便以后恢复。
            # ("rough", "削刀", _rough_mesh(), 0.085, 0.010, -0.12,
            #  np.array([0.060, 0.0095, 0.0], dtype=np.float64)),
            ("detail", "细节笔刀", _detail_mesh(), 0.0, -0.040, 0.0,
             np.array([0.024, 0.0056, 0.0], dtype=np.float64)),
        ]
        for name, label, mesh, x, z, yaw, tip_local in specs:
            local_mesh = copy.deepcopy(mesh)
            local_mesh.compute_vertex_normals()
            home = np.array([x, base_y, self.mat_z + z], dtype=np.float64)
            rotation = o3d.geometry.get_rotation_matrix_from_xyz((0.0, yaw, 0.0))
            mesh.rotate(rotation, center=(0.0, 0.0, 0.0))
            mesh.translate(home)
            mesh.compute_vertex_normals()
            grab_local = np.array([-0.060, 0.020, 0.0], dtype=np.float64)
            grab_point = rotation @ grab_local + home
            center = np.asarray(mesh.get_center(), dtype=np.float64)
            self.tools[name] = Tool(
                name, label, mesh, grab_point, home, center, center.copy(),
                local_mesh, tip_local,
            )

    def add(self) -> None:
        if self._added:
            return
        self._build()
        self.vis.add_geometry(self._mat, reset_bounding_box=False)
        self.vis.add_geometry(self._border, reset_bounding_box=False)
        for tool in self.tools.values():
            self.vis.add_geometry(tool.mesh, reset_bounding_box=False)
        self._added = True

    # ---- 交互 ---------------------------------------------------------

    @property
    def selected(self) -> str | None:
        return self._selected

    def tool_positions(self) -> dict[str, np.ndarray]:
        return {name: tool.grab_point.copy() for name, tool in self.tools.items()}

    def pick(self, point_scene: np.ndarray, max_distance: float = 0.080) -> str | None:
        """返回离捏合点最近的工具名；没有在范围内则返回 None。"""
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
            if name == self._held_name:
                color = None
            elif name == self._selected:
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
        """手指指向时调用；高亮最近的工具，返回工具名。"""
        hover = None if point_scene is None else self.pick(point_scene)
        if hover != self._hover:
            self._hover = hover
            self._refresh_rings()
        return hover

    def select(self, name: str | None) -> str | None:
        """捏合拿取工具；``None`` 表示放下。"""
        if name is not None and name not in self.tools:
            raise ValueError(f"unknown tool: {name!r}")
        if name != self._selected:
            self._selected = name
            self._refresh_rings()
        return self._selected

    @property
    def held(self) -> str | None:
        return self._held_name

    def begin_hold(self, name: str) -> None:
        """把工具从垫子上拿起来：隐藏原位网格，换成一个可自由摆姿态的副本。"""
        if name not in self.tools:
            raise ValueError(f"unknown tool: {name!r}")
        if self._held_name == name:
            return
        if self._held_name is not None:
            self.end_hold()
        tool = self.tools[name]
        self._held_name = name
        self._held_mesh = copy.deepcopy(tool.local_mesh)
        self._held_vertices = np.asarray(self._held_mesh.vertices).copy()
        self._held_normals = np.asarray(self._held_mesh.vertex_normals).copy()
        # 第一帧还没拿到指针位置时，先让副本停在垫子原位，避免出现在原点。
        self._held_mesh.vertices = o3d.utility.Vector3dVector(
            np.asarray(tool.mesh.vertices)
        )
        self._held_mesh.vertex_normals = o3d.utility.Vector3dVector(
            np.asarray(tool.mesh.vertex_normals)
        )
        self.vis.add_geometry(self._held_mesh, reset_bounding_box=False)
        self.vis.remove_geometry(tool.mesh, reset_bounding_box=False)
        ring = self._rings.get(name)
        if ring is not None and self._ring_added.get(name):
            self.vis.remove_geometry(ring, reset_bounding_box=False)
            self._ring_added[name] = False
        self._refresh_rings()

    def set_held_pose(self, tip_scene: np.ndarray, normal_scene: np.ndarray) -> None:
        """让刀尖落在 tip_scene，刀身沿表面法线朝外（法线朝外时刀柄在表面外侧）。"""
        if self._held_name is None or self._held_mesh is None:
            return
        tip = np.asarray(tip_scene, dtype=np.float64)
        normal = np.asarray(normal_scene, dtype=np.float64)
        if tip.shape != (3,) or normal.shape != (3,):
            raise ValueError("tip and normal must be length-3 vectors")
        length = float(np.linalg.norm(normal))
        if not np.isfinite(tip).all() or not np.isfinite(normal).all() or length < 1e-9:
            return
        normal = normal / length
        x_axis = -normal
        up = np.array([0.0, 1.0, 0.0])
        if abs(float(x_axis @ up)) > 0.95:
            up = np.array([0.0, 0.0, 1.0])
        y_axis = up - float(up @ x_axis) * x_axis
        y_length = float(np.linalg.norm(y_axis))
        if y_length < 1e-9:
            return
        y_axis /= y_length
        z_axis = np.cross(x_axis, y_axis)
        z_axis /= np.linalg.norm(z_axis)
        y_axis = np.cross(z_axis, x_axis)
        rotation = np.column_stack((x_axis, y_axis, z_axis))
        tool = self.tools[self._held_name]
        translation = tip - rotation @ tool.tip_local
        self._held_mesh.vertices = o3d.utility.Vector3dVector(
            self._held_vertices @ rotation.T + translation
        )
        self._held_mesh.vertex_normals = o3d.utility.Vector3dVector(
            self._held_normals @ rotation.T
        )
        self.vis.update_geometry(self._held_mesh)

    def end_hold(self) -> None:
        if self._held_name is None:
            return
        name = self._held_name
        if self._held_mesh is not None:
            self.vis.remove_geometry(self._held_mesh, reset_bounding_box=False)
        self._held_name = None
        self._held_mesh = None
        self._held_vertices = None
        self._held_normals = None
        if name in self.tools:
            self.vis.add_geometry(self.tools[name].mesh, reset_bounding_box=False)
        self._refresh_rings()

    def set_tool_position(self, name: str, target_center: np.ndarray) -> None:
        """把工具整体平移到目标中心（保留给不使用 begin_hold 的调用方）。"""
        tool = self.tools[name]
        target = np.asarray(target_center, dtype=np.float64)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("target_center must be a finite length-3 vector")
        delta = target - tool.center
        tool.mesh.translate(delta)
        tool.center += delta
        tool.grab_point += delta
        ring = self._rings.get(name)
        if ring is not None and self._ring_added.get(name):
            ring.translate(delta)
            self.vis.update_geometry(ring)
        self.vis.update_geometry(tool.mesh)

    def reset_tool(self, name: str | None = None) -> None:
        """把工具放回垫子上的初始位置。"""
        names = [name] if name is not None else list(self.tools)
        for tool_name in names:
            self.set_tool_position(tool_name, self.tools[tool_name].home_center)

    def release(self) -> None:
        self.select(None)

    def reset(self) -> None:
        if self._held_name is not None:
            self.end_hold()
        self.reset_tool()
        self.release()
        self._hover = None
        self._refresh_rings()


__all__ = ["Tool", "ToolRack"]
