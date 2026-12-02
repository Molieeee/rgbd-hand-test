"""把手势接触点稳定映射到泥坯表面，并执行局部抹平笔画。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sculpt import (
    BrushCommand,
    PickResult,
    StrokeSampler,
    Topology,
    apply_brush,
)


@dataclass(frozen=True)
class FlattenUpdate:
    """一帧抹平结果；场景坐标单位为米。"""

    active: bool
    applied: bool
    contact_distance_m: float
    changed_vertices: int = 0
    stroke_id: int = 0
    reason: str = ""


class FlattenController:
    """将手持接触点投影到最近泥坯顶点并持续施加整平笔刷。

    输入使用场景坐标，控制器内部通过 ``ClayMesh.pose_scene`` 转回局部坐标。
    这样手、泥坯或相机视角发生变化时，算法和拓扑不需要跟着重写。
    """

    def __init__(
        self,
        clay,
        radius_m: float = .04875,
        strength: float = .85,
        contact_tolerance_m: float = .055,
    ):
        self.clay = clay
        self.topology = Topology(clay.initial_vertices, clay.triangles)
        self.sampler = StrokeSampler(spacing_factor=.25)
        self.radius_m = 0.0
        self.strength = 0.0
        self.contact_tolerance_m = 0.0
        self.set_radius(radius_m)
        self.set_strength(strength)
        self.set_contact_tolerance(contact_tolerance_m)

    @property
    def active(self) -> bool:
        return self.sampler.active

    def set_radius(self, radius_m: float) -> None:
        radius = float(radius_m)
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("radius_m must be positive and finite")
        self.radius_m = radius

    def set_strength(self, strength: float) -> None:
        strength = float(strength)
        if not np.isfinite(strength) or strength <= 0:
            raise ValueError("strength must be positive and finite")
        self.strength = min(strength, 1.0)

    def set_contact_tolerance(self, tolerance_m: float) -> None:
        tolerance = float(tolerance_m)
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("contact_tolerance_m must be positive and finite")
        self.contact_tolerance_m = tolerance

    def reset(self) -> None:
        self.sampler.end()

    def end(self) -> None:
        self.sampler.end()

    def _localized_contact(self, contact_scene, palm_normal_scene):
        try:
            point = np.asarray(contact_scene, dtype=np.float64)
            normal = np.asarray(palm_normal_scene, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if point.shape != (3,) or normal.shape != (3,):
            return None
        if not np.isfinite(point).all() or not np.isfinite(normal).all():
            return None
        normal_length = float(np.linalg.norm(normal))
        if normal_length < 1e-12:
            return None
        pose = self.clay.pose_scene
        rotation = pose[:3, :3]
        point_local = rotation.T @ (point - pose[:3, 3])
        normal_local = rotation.T @ (normal / normal_length)
        return point_local, normal_local

    def apply(
        self,
        contact_scene,
        palm_normal_scene,
        dt: float,
    ) -> FlattenUpdate:
        """执行一帧抹平；contact_scene 为 None 时结束当前笔画。"""
        try:
            dt = float(dt)
        except (TypeError, ValueError):
            dt = 0.0
        if contact_scene is None or palm_normal_scene is None or dt <= 0:
            self.end()
            return FlattenUpdate(False, False, float("inf"), reason="contact inactive")

        localized = self._localized_contact(contact_scene, palm_normal_scene)
        if localized is None:
            self.end()
            return FlattenUpdate(False, False, float("inf"), reason="contact invalid")
        contact_local, palm_normal_local = localized

        vertices = self.clay.vertices_local
        nearest = self.topology.nearest_vertex(contact_local, vertices)
        if nearest < 0:
            self.end()
            return FlattenUpdate(False, False, float("inf"), reason="mesh empty")
        distance = float(np.linalg.norm(vertices[nearest] - contact_local))
        tolerance = max(self.contact_tolerance_m, self.radius_m * 1.10)
        if distance > tolerance:
            self.end()
            return FlattenUpdate(False, False, distance, reason="outside contact range")

        surface_normal = self.topology.vertex_normals(vertices)[nearest]
        if np.linalg.norm(surface_normal) < 1e-12:
            self.end()
            return FlattenUpdate(False, False, distance, reason="surface normal missing")
        if abs(float(np.dot(surface_normal, palm_normal_local))) < 0.10:
            self.end()
            return FlattenUpdate(False, False, distance, reason="palm not parallel")

        point = vertices[nearest]
        if not self.sampler.active:
            stamps = [self.sampler.begin(vertices, point, surface_normal)]
        else:
            stamps = self.sampler.step(point, surface_normal, self.radius_m)
            if not stamps:
                self.end()
                return FlattenUpdate(False, False, distance, reason="contact jump")

        stroke_start = self.sampler.stroke_start
        stroke_id = int(self.sampler.stroke_id or 0)
        current = vertices
        changed = 0
        any_applied = False
        stamp_dt = dt / len(stamps)
        for stamp in stamps:
            pick = PickResult(
                True,
                0,
                stamp.point_local,
                stamp.normal_local,
                distance,
                self.clay.version,
            )
            command = BrushCommand(
                "flatten",
                self.radius_m,
                self.strength,
                stamp_dt,
                stroke_id,
            )
            result = apply_brush(
                current,
                pick,
                command,
                self.topology,
                stroke_start=stroke_start,
            )
            current = result.vertices
            changed = max(changed, int(result.changed_indices.size))
            any_applied = any_applied or result.applied

        if any_applied:
            self.clay.set_vertices(current)
        return FlattenUpdate(
            True,
            any_applied,
            distance,
            changed_vertices=changed,
            stroke_id=stroke_id,
        )


__all__ = ["FlattenController", "FlattenUpdate"]
