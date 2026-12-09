"""可变拓扑的泥坯：用布尔差直接挖掉球/胶囊/盒子刀具体积。

和 ``ClayMesh`` 保持相同的局部坐标/位姿接口，但三角形数组会随切削变化。
内部一直保留 ``manifold3d.Manifold`` 对象做布尔运算，只在显示时把它转成
三角形网格；这样连续切削不会因为反复 Trimesh 往返而产生非实体碎片。
"""
from __future__ import annotations

import numpy as np
import open3d as o3d

from .clay_mesh import CLAY_COLOR, ClayMesh


class BooleanClay:
    def __init__(
        self,
        radius: float = 0.075,
        height: float = 0.18,
        radial_segments: int = 144,
        height_segments: int = 72,
        cap_segments: int = 24,
    ):
        base = ClayMesh(
            radius=radius,
            height=height,
            radial_segments=radial_segments,
            height_segments=height_segments,
            cap_segments=cap_segments,
        )
        self.radius = float(radius)
        self.height = float(height)
        self._vertices = np.asarray(base.vertices_local, dtype=np.float64)
        self._triangles = np.asarray(base.triangles, dtype=np.int32)
        self._initial_vertices = self._vertices.copy()
        self._initial_triangles = self._triangles.copy()
        self._pose = np.eye(4)
        self.color = np.asarray(CLAY_COLOR, dtype=np.float64)
        self.version = 0
        self.shape_version = 0
        self.topology_version = 0
        self._manifold = self._build_manifold(
            self._vertices, self._triangles
        )

    @staticmethod
    def _build_manifold(vertices, triangles):
        import manifold3d

        return manifold3d.Manifold(
            mesh=manifold3d.Mesh(
                vert_properties=np.asarray(vertices, dtype=np.float32),
                tri_verts=np.asarray(triangles, dtype=np.uint32),
            )
        )

    # ---- 与 ClayMesh 兼容的接口 ----------------------------------------
    @property
    def vertices_local(self):
        return self._vertices.copy()

    @property
    def triangles(self):
        return self._triangles.copy()

    @property
    def initial_vertices(self):
        return self._initial_vertices.copy()

    @property
    def pose_scene(self):
        return self._pose.copy()

    def set_vertices(self, vertices):
        vertices = np.asarray(vertices, dtype=np.float64)
        if vertices.shape != self._vertices.shape:
            raise ValueError(
                f"vertices must have shape {self._vertices.shape}, "
                f"got {vertices.shape}"
            )
        if not np.isfinite(vertices).all():
            raise ValueError("vertices must be finite")
        if not np.array_equal(vertices, self._vertices):
            self._vertices = vertices.copy()
            self._manifold = self._build_manifold(
                self._vertices, self._triangles
            )
            self.version += 1
            self.shape_version += 1

    def set_pose(self, pose_scene):
        pose = np.asarray(pose_scene, dtype=np.float64)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("pose must be a finite 4x4 rigid transform")
        rotation = pose[:3, :3]
        if (
            not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-8, rtol=0)
        ):
            raise ValueError("pose must contain a proper rotation and translation")
        if not np.array_equal(pose, self._pose):
            self._pose = pose.copy()
            self.version += 1

    def reset(self):
        self._vertices = self._initial_vertices.copy()
        self._triangles = self._initial_triangles.copy()
        self._manifold = self._build_manifold(
            self._vertices, self._triangles
        )
        self.version += 1
        self.shape_version += 1
        self.topology_version += 1

    def mesh_local(self, initial: bool = False):
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(
                self._initial_vertices if initial else self._vertices
            ),
            o3d.utility.Vector3iVector(
                self._initial_triangles if initial else self._triangles
            ),
        )
        mesh.paint_uniform_color(CLAY_COLOR)
        mesh.compute_vertex_normals()
        return mesh

    def mesh_scene(self):
        mesh = self.mesh_local()
        mesh.transform(self._pose)
        return mesh

    # ---- 布尔切削 -------------------------------------------------------
    def replace_mesh(self, vertices, triangles):
        vertices = np.asarray(vertices, dtype=np.float64)
        triangles = np.asarray(triangles, dtype=np.int32)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
            raise ValueError("vertices must be a non-empty (N, 3) array")
        if not np.isfinite(vertices).all():
            raise ValueError("vertices must be finite")
        if triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) == 0:
            raise ValueError("triangles must be a non-empty (M, 3) array")
        if triangles.min() < 0 or triangles.max() >= len(vertices):
            raise ValueError("triangle index out of range")
        self._vertices = vertices
        self._triangles = triangles
        self._manifold = self._build_manifold(vertices, triangles)
        self.version += 1
        self.shape_version += 1
        self.topology_version += 1

    def snapshot_manifold(self):
        """返回当前实体的 Manifold 快照（不可变，可直接用于差运算）。"""
        return self._manifold

    @staticmethod
    def cutter_manifold(cutter):
        """把 trimesh 刀具转成 Manifold；失败返回 None。"""
        try:
            return BooleanClay._build_manifold(
                np.asarray(cutter.vertices, dtype=np.float64),
                np.asarray(cutter.faces, dtype=np.int64),
            )
        except Exception as exc:
            print(f"boolean skipped: bad cutter ({exc})")
            return None

    def _set_from_manifold(self, result, *, keep_largest: bool = True) -> bool:
        if result is None or result.is_empty():
            print("boolean skipped: empty result")
            return False
        try:
            parts = result.decompose()
        except Exception:
            parts = [result]
        if keep_largest and len(parts) > 1:
            result = max(parts, key=lambda m: abs(float(m.volume())))
        mesh = result.to_mesh64()
        vertices = np.asarray(mesh.vert_properties, dtype=np.float64)
        triangles = np.asarray(mesh.tri_verts, dtype=np.int32)
        if len(triangles) == 0:
            print("boolean skipped: empty mesh")
            return False
        # 只清理“显示/拾取用的”网格；布尔状态仍用 Manifold，
        # 避免反复 Trimesh 往返把实体弄坏。
        try:
            import trimesh as _trimesh

            display = _trimesh.Trimesh(
                vertices=vertices,
                faces=triangles,
                process=False,
            )
            display.merge_vertices()
            display.update_faces(display.nondegenerate_faces())
            display.update_faces(display.unique_faces())
            display.remove_unreferenced_vertices()
            if len(display.faces):
                vertices = np.asarray(display.vertices, dtype=np.float64)
                triangles = np.asarray(display.faces, dtype=np.int32)
        except Exception:
            pass
        self._manifold = result
        self._vertices = vertices
        self._triangles = triangles
        self.version += 1
        self.shape_version += 1
        self.topology_version += 1
        return True

    def smooth_surface(self, iterations: int = 2, lamb: float = 0.4,
                       nu: float = 0.5) -> bool:
        """对当前实体做一次轻量 Taubin 平滑，抹掉手控刀具留下的台阶。"""
        if iterations <= 0:
            return False
        try:
            import trimesh
            from trimesh.smoothing import filter_taubin

            mesh = trimesh.Trimesh(
                vertices=self._vertices,
                faces=self._triangles,
                process=False,
            )
            mesh.merge_vertices()
            filter_taubin(
                mesh,
                lamb=float(lamb),
                nu=float(nu),
                iterations=int(iterations),
            )
            self._manifold = self._build_manifold(mesh.vertices, mesh.faces)
            self._vertices = np.asarray(mesh.vertices, dtype=np.float64)
            self._triangles = np.asarray(mesh.faces, dtype=np.int32)
            self.version += 1
            self.shape_version += 1
            self.topology_version += 1
            return True
        except Exception as exc:
            print(f"surface smoothing skipped: {exc}")
            return False

    def subtract(self, cutter, *, keep_largest: bool = True) -> bool:
        """从当前泥坯中挖掉 ``cutter``（用于单次操作）。"""
        cutter_manifold = self.cutter_manifold(cutter)
        if cutter_manifold is None:
            return False
        try:
            result = self._manifold - cutter_manifold
        except Exception as exc:
            print(f"boolean skipped: {type(exc).__name__}: {exc}")
            return False
        return self._set_from_manifold(
            result, keep_largest=keep_largest
        )

    def apply_union_cut(
        self, base_manifold, cutter_manifold, *, keep_largest: bool = True
    ) -> bool:
        """``base - cutter_union``：一笔从起点快照重新算，不会越刻越深。"""
        if cutter_manifold is None:
            return False
        try:
            result = base_manifold - cutter_manifold
        except Exception as exc:
            print(f"boolean skipped: {type(exc).__name__}: {exc}")
            return False
        return self._set_from_manifold(
            result, keep_largest=keep_largest
        )

    def close(self) -> None:
        """显式释放 nanobind 持有的 Manifold 实体。"""
        self._manifold = None


__all__ = ["BooleanClay"]
