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
from render.tool_rack_proto import ToolRack

# 三种工具都用球/胶囊刀口：
#   刻刀 "sphere"   ：5.5 mm 球形凹槽；
#   削刀 "flat"     ：固定深度平面的平底槽；
#   细节笔刀 "sphere"：3 mm 小球，局部细节，收尾只清超长三角片。
TOOL_CONFIG = {
    "knife": {
        "label": "刻刀",
        "kind": "sphere",
        "radius": 0.0055,
        "strength": 0.8,
        "max_stroke": 0.008,
    },
    "rough": {
        "label": "削刀",
        "kind": "flat",
        "radius": 0.0055,
        "strength": 1.0,
        "max_stroke": 0.008,
        "thickness": 0.0050,
    },
    "detail": {
        "label": "细节笔刀",
        "kind": "sphere",
        "radius": 0.0030,
        "strength": 0.8,
        "max_stroke": 0.005,
    },
}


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
    # 用命中三角形的重心坐标插值顶点法线：面法线在跨三角形时会跳变，
    # 而笔画开始时的切削平面方向和工具姿态都直接取自这里。
    vertex_normals = np.asarray(
        scene.clay_visual.vertex_normals, dtype=np.float64
    )
    if vertex_normals.shape == vertices.shape:
        triangle = triangles[index]
        weights = np.array([1.0 - u[index] - v[index], u[index], v[index]])
        normal = weights @ vertex_normals[triangle]
    else:
        normal = np.cross(e1[index], e2[index])
    length = float(np.linalg.norm(normal))
    if length < 1e-12:
        normal = np.cross(e1[index], e2[index])
        length = float(np.linalg.norm(normal))
    normal /= length
    if float(normal @ direction) > 0.0:
        normal = -normal
    return distance, point, normal


def ball_cut(
    vertices,
    segment_start,
    segment_end,
    normal_local,
    *,
    radius: float,
    mode: str,
    thickness: float = 0.0,
    stroke_start=None,
    max_stroke: float | None = None,
    vertex_normals=None,
    align_min: float = 0.8,
    edge_dirs=None,
    edge_scales=None,
    edge_face_a=None,
    edge_face_b=None,
):
    """用球/胶囊刀口切削表面；``segment_start``→``segment_end`` 是光标轨迹。

    足迹按到三维刀轴（线段）的距离 ``<= radius`` 判定，所以端面、侧面和
    两者的棱边在同一套判定里，不再只按某一面的切平面投影。
    ``vertex_normals`` 应传**笔画开始时**的顶点法线（整个笔画固定），否则
    切完法线变化会让同一顶点在平面/侧面两支之间来回切换、重复叠加。

    * ``mode="flat"``：与笔画法线同向的面压到固定深度平面 ``-thickness``；
      其他面按各自法线压入 ``thickness``。两者都以笔画起点为绝对基准，
      重复印章不会越削越深。
    * ``mode="sphere"``：球心沿笔画法线外抬 0.2 mm，球/胶囊内的顶点沿
      “球心→顶点”径向推到球面。这样在平面和棱边上都不会沿单一方向
      发散，而且推到球面后再调用不会继续移动。
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    start = np.asarray(segment_start, dtype=np.float64)
    end = np.asarray(segment_end, dtype=np.float64)
    normal = np.asarray(normal_local, dtype=np.float64)
    normal /= np.linalg.norm(normal)
    radius = float(radius)
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    if mode not in ("flat", "sphere"):
        raise ValueError("mode must be 'flat' or 'sphere'")
    if vertex_normals is None:
        normals = np.tile(normal, (len(vertices), 1))
    else:
        normals = np.array(vertex_normals, dtype=np.float64, copy=True)
        lengths = np.linalg.norm(normals, axis=1)
        good = lengths > 1e-12
        normals[good] /= lengths[good, None]
        normals[~good] = normal

    new_vertices = vertices.copy()
    used_edge = False
    if mode == "flat":
        axis_start, axis_end = start, end
    else:
        # 球心抬到表面外侧，保证顶面顶点也在球内、能沿径向压到下半球面。
        lift = 0.0002 * normal
        axis_start, axis_end = start + lift, end + lift

    axis = axis_end - axis_start
    axis_length2 = float(axis @ axis)
    delta_axis = vertices - axis_start
    if axis_length2 > 1e-18:
        t = np.clip((delta_axis @ axis) / axis_length2, 0.0, 1.0)
    else:
        t = np.zeros(len(vertices), dtype=np.float64)
    closest = axis_start[None, :] + t[:, None] * axis[None, :]
    offset = vertices - closest
    distance = np.linalg.norm(offset, axis=1)
    footprint = distance <= radius

    if mode == "flat":
        target = -float(thickness)
        height = (vertices - start) @ normal
        alignment = np.einsum("ij,j->i", normals, normal)
        start_vertices = None
        if stroke_start is not None:
            candidate = np.asarray(stroke_start, dtype=np.float64)
            if candidate.shape == vertices.shape:
                start_vertices = candidate

        # 刀口覆盖到尖锐棱边时，棱边两侧不是各自独立偏移就够的：
        # 曲面侧压入 thickness 后，顶面靠近棱边的那一圈还留在侧向
        # 切削面之外，会翻出一条台阶/毛刺。正确做法是把两个相邻面的
        # 半空间偏移同时作用到刀口内所有顶点，让这条带“塌”到两平面
        # 的交线上（棱边本身就在交线上）。
        both_planes = False
        if (
            edge_scales is not None
            and edge_face_a is not None
            and edge_face_b is not None
        ):
            scales_all = np.asarray(edge_scales, dtype=np.float64)
            sharp_here = footprint & (scales_all > 0.0)
            if np.any(sharp_here):
                candidates = np.flatnonzero(sharp_here)
                idx = int(
                    candidates[int(np.argmin(distance[candidates]))]
                )
                support = (
                    start_vertices[idx]
                    if start_vertices is not None
                    else vertices[idx]
                )
                face_a = np.asarray(edge_face_a[idx], dtype=np.float64)
                face_b = np.asarray(edge_face_b[idx], dtype=np.float64)
                depth_a = (
                    (vertices - support) @ face_a + float(thickness)
                )
                depth_b = (
                    (vertices - support) @ face_b + float(thickness)
                )
                step_a = np.maximum(depth_a, 0.0)
                step_b = np.maximum(depth_b, 0.0)
                new_vertices[footprint] -= (
                    face_a[None, :] * step_a[footprint, None]
                    + face_b[None, :] * step_b[footprint, None]
                )
                both_planes = True
                used_edge = True

        active = np.full(len(vertices), not both_planes)

        # 棱边：按相邻两个面的真实法线预计算一个偏移方向，沿它走
        # thickness*scale 恰好同时满足两个面的 thickness 偏移。这样无论
        # 笔画起在平面还是曲面，棱边都会落在两个偏移面的交线上，不会
        # 因为面积加权法线偏一点而留下凸起/折痕。
        edge_here = np.zeros(len(vertices), dtype=bool)
        if not both_planes and edge_dirs is not None and edge_scales is not None:
            scales = np.asarray(edge_scales, dtype=np.float64)
            dirs = np.asarray(edge_dirs, dtype=np.float64)
            edge_here = footprint & (scales > 0.0)
            if np.any(edge_here):
                local_dirs = dirs[edge_here]
                target_step = float(thickness) * scales[edge_here]
                if start_vertices is not None:
                    inward = np.einsum(
                        "ij,ij->i",
                        start_vertices[edge_here] - vertices[edge_here],
                        local_dirs,
                    )
                    step = target_step - inward
                else:
                    step = target_step.copy()
                need = step > 1e-12
                if np.any(need):
                    selected = np.flatnonzero(edge_here)[need]
                    new_vertices[selected] -= (
                        local_dirs[need] * step[need, None]
                    )

        # 与笔画法线同向的面：压到固定深度平面。
        on_plane = footprint & active & ~edge_here & (alignment >= align_min)
        on_plane &= height > target + 1e-12
        if np.any(on_plane):
            displacement = height[on_plane] - target
            new_vertices[on_plane] -= (
                normal[None, :] * displacement[:, None]
            )

        # 与笔画法线不同向、也不在棱边上的面（顶面/另一侧）：
        # 沿自己的法线压入厚度。
        on_side = footprint & active & ~edge_here & (alignment < align_min)
        if np.any(on_side):
            step = np.full(int(on_side.sum()), float(thickness))
            if start_vertices is not None:
                inward = np.einsum(
                    "ij,ij->i",
                    start_vertices[on_side] - vertices[on_side],
                    normals[on_side],
                )
                step = np.maximum(float(thickness) - inward, 0.0)
            need = step > 1e-12
            if np.any(need):
                selected = np.flatnonzero(on_side)[need]
                new_vertices[selected] -= (
                    normals[selected] * step[need, None]
                )
    else:
        if edge_scales is not None:
            scales_all = np.asarray(edge_scales, dtype=np.float64)
            if np.any(footprint & (scales_all > 0.0)):
                used_edge = True
        # 只处理严格在球/胶囊内部的顶点；已经落在球面上的不再移动。
        # 胶囊表面在顶点移动后“最近点”可能变化，迭代几次让它稳定到
        # 真正的胶囊表面，避免重叠印章把同一处越推越深。
        for _ in range(3):
            moved_delta = new_vertices - axis_start
            if axis_length2 > 1e-18:
                t = np.clip(
                    (moved_delta @ axis) / axis_length2, 0.0, 1.0
                )
            else:
                t = np.zeros(len(vertices), dtype=np.float64)
            closest = axis_start[None, :] + t[:, None] * axis[None, :]
            offset = new_vertices - closest
            distance = np.linalg.norm(offset, axis=1)
            inside = distance < radius - 1e-12
            if not np.any(inside):
                break
            a = np.einsum(
                "ij,ij->i", offset[inside], normals[inside]
            )
            disc = a * a + radius * radius - distance[inside] ** 2
            step = a + np.sqrt(np.maximum(disc, 0.0))
            new_vertices[inside] -= (
                normals[inside] * step[:, None]
            )

    if stroke_start is not None and max_stroke is not None:
        total = new_vertices - stroke_start
        magnitude = np.linalg.norm(total, axis=1)
        over = magnitude > max_stroke
        if np.any(over):
            scale = max_stroke / magnitude[over]
            new_vertices[over] = (
                stroke_start[over] + total[over] * scale[:, None]
            )

    changed = np.any(new_vertices != vertices, axis=1)
    max_displacement = float(
        np.linalg.norm(new_vertices - vertices, axis=1).max()
    )
    return new_vertices, changed, max_displacement, used_edge


def sharp_edge_offsets(vertices, triangles, sharp_cos: float = 0.866):
    """预计算棱边的“双面偏移”方向和倍率。

    对顶点 v 的每条入射边，如果两侧面法线夹角较大（``n1·n2 < sharp_cos``），
    记录最锐的那条棱。沿 ``dir = normalize(n1+n2)`` 走
    ``thickness * sqrt(2/(1+n1·n2))`` 时，两个面都正好被偏移 thickness。
    用这个代替面积加权顶点法线，棱边就不会因为法线偏一点而落后成毛刺。
    非棱边顶点 ``scales = 0``。
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]
    face_normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(face_normals, axis=1)
    valid = lengths > 1e-15
    face_normals[valid] /= lengths[valid, None]
    face_normals[~valid] = 0.0

    edge_faces: dict[tuple[int, int], list[int]] = {}
    for face_index, triangle in enumerate(triangles):
        i0, i1, i2 = int(triangle[0]), int(triangle[1]), int(triangle[2])
        for i, j in ((i0, i1), (i1, i2), (i2, i0)):
            key = (i, j) if i < j else (j, i)
            edge_faces.setdefault(key, []).append(face_index)

    count = len(vertices)
    best_cos = np.ones(count, dtype=np.float64)
    best_dir = np.zeros((count, 3), dtype=np.float64)
    best_a = np.zeros((count, 3), dtype=np.float64)
    best_b = np.zeros((count, 3), dtype=np.float64)
    for (i, j), faces in edge_faces.items():
        if len(faces) != 2:
            continue
        n1 = face_normals[faces[0]]
        n2 = face_normals[faces[1]]
        cos_angle = float(n1 @ n2)
        if cos_angle >= sharp_cos:
            continue
        direction = n1 + n2
        length = float(np.linalg.norm(direction))
        if length < 1e-12:
            continue
        direction /= length
        if cos_angle < best_cos[i]:
            best_cos[i] = cos_angle
            best_dir[i] = direction
            best_a[i] = n1
            best_b[i] = n2
        if cos_angle < best_cos[j]:
            best_cos[j] = cos_angle
            best_dir[j] = direction
            best_a[j] = n1
            best_b[j] = n2

    scales = np.zeros(count, dtype=np.float64)
    sharp = best_cos < sharp_cos
    clipped = np.clip(best_cos[sharp], -0.99, 0.99)
    scales[sharp] = np.sqrt(2.0 / (1.0 + clipped))
    best_dir[~sharp] = 0.0
    return best_dir, scales, best_a, best_b


def smooth_region(vertices, topology, mask, iterations=5, alpha=0.5):
    """只在 ``mask`` 内做 Laplacian 平滑；用来把棱边削出的褶皱/塌陷抹圆。

    区域外的顶点保持不动，作为锚点，所以平面和远处刀底不会被带走。
    """
    vertices = np.array(vertices, dtype=np.float64, copy=True)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return vertices
    edges = topology.edges
    count = len(vertices)
    degree = np.bincount(edges.ravel(), minlength=count)
    has_neighbors = degree > 0
    for _ in range(iterations):
        sums = np.zeros_like(vertices)
        np.add.at(sums, edges[:, 0], vertices[edges[:, 1]])
        np.add.at(sums, edges[:, 1], vertices[edges[:, 0]])
        means = np.zeros_like(vertices)
        means[has_neighbors] = (
            sums[has_neighbors] / degree[has_neighbors, None]
        )
        update = mask & has_neighbors
        vertices[update] += alpha * (means[update] - vertices[update])
    return vertices


def long_edge_cleanup(
    vertices,
    topology,
    median_edge,
    *,
    factor=2.0,
    iterations=3,
    alpha=0.5,
    passes=3,
):
    """只松弛被拉得异常长的三角形边，不动正常大小的细节。

    尖刺/边界墙会把局部边拉到中位边长的 2 倍以上；只对这些边的顶点
    （加一圈邻居）做 Laplacian，正常的小刀痕边长接近中位数，不会被碰。
    """
    vertices = np.array(vertices, dtype=np.float64, copy=True)
    edges = topology.edges
    threshold = float(factor) * float(median_edge)
    count = len(vertices)
    for _ in range(passes):
        lengths = np.linalg.norm(
            vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1
        )
        long_edges = lengths > threshold
        if not np.any(long_edges):
            break
        mask = np.zeros(count, dtype=bool)
        mask[edges[long_edges, 0]] = True
        mask[edges[long_edges, 1]] = True
        expanded = mask.copy()
        np.logical_or.at(expanded, edges[:, 0], mask[edges[:, 1]])
        np.logical_or.at(expanded, edges[:, 1], mask[edges[:, 0]])
        vertices = smooth_region(
            vertices,
            topology,
            expanded,
            iterations=iterations,
            alpha=alpha,
        )
    return vertices


def spike_cleanup(
    vertices,
    topology,
    median_edge,
    *,
    factor=0.3,
    min_deviation=0.0005,
    passes=3,
    iterations=4,
    alpha=0.5,
):
    """找出孤立尖刺顶点并局部松弛。

    只按本笔画移动过的顶点做收尾平滑时，偶尔会漏掉上一笔留下的、或刚好
    在掩码边缘的一两个尖刺。这里对整张网格做几轮检测：

    * 顶点到邻居均值的偏差超过 ``factor * median_edge``；
    * 并且它要么是孤立的（高偏差邻居 <= 1 个），要么明显高于所有邻居。
      端面/侧面的整圈棱边是连续高点（每点有两个高邻居），不会被误判。

    命中的尖刺连同两圈邻居一起平滑，直到没有明显尖刺。
    """
    vertices = np.array(vertices, dtype=np.float64, copy=True)
    threshold = max(float(factor) * float(median_edge), float(min_deviation))
    edges = topology.edges
    count = len(vertices)
    degree = np.bincount(edges.ravel(), minlength=count)
    has_neighbors = degree > 0
    for _ in range(passes):
        sums = np.zeros_like(vertices)
        np.add.at(sums, edges[:, 0], vertices[edges[:, 1]])
        np.add.at(sums, edges[:, 1], vertices[edges[:, 0]])
        means = np.zeros_like(vertices)
        means[has_neighbors] = (
            sums[has_neighbors] / degree[has_neighbors, None]
        )
        deviation = np.linalg.norm(vertices - means, axis=1)
        high = has_neighbors & (deviation > threshold)
        if not np.any(high):
            break

        high_count = np.zeros(count, dtype=np.int64)
        np.add.at(high_count, edges[:, 0], high[edges[:, 1]])
        np.add.at(high_count, edges[:, 1], high[edges[:, 0]])
        neighbor_max = np.zeros(count, dtype=np.float64)
        np.maximum.at(neighbor_max, edges[:, 0], deviation[edges[:, 1]])
        np.maximum.at(neighbor_max, edges[:, 1], deviation[edges[:, 0]])
        spikes = high & (
            (high_count <= 1) | (deviation > 1.5 * neighbor_max)
        )
        if not np.any(spikes):
            break

        mask = spikes.copy()
        for _ in range(2):
            expanded = mask.copy()
            np.logical_or.at(expanded, edges[:, 0], mask[edges[:, 1]])
            np.logical_or.at(expanded, edges[:, 1], mask[edges[:, 0]])
            mask = expanded
        vertices = smooth_region(
            vertices, topology, mask, iterations=iterations, alpha=alpha
        )
    return vertices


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


def ray_to_local(clay: ClayMesh, ray):
    """把场景坐标射线转换到泥坯局部坐标；无效射线返回 None。"""
    if ray is None:
        return None
    origin, direction = ray
    pose = clay.pose_scene
    rotation = pose[:3, :3]
    translation = pose[:3, 3]
    local_origin = rotation.T @ (np.asarray(origin) - translation)
    local_direction = rotation.T @ np.asarray(direction)
    length = float(np.linalg.norm(local_direction))
    if length < 1e-12:
        return None
    return local_origin, local_direction / length


def stroke_cursor(
    clay: ClayMesh,
    ray,
    stroke_origin,
    stroke_normal,
    view_normal,
):
    """把光标投影到笔画开始时固定的切平面上（局部坐标）。

    笔画期间不再用变形后网格的射线交点来判断“鼠标有没有动”：刀压下去
    以后，同一像素的射线交点会沿射线后退（切削 1.2 mm 时约 1.7 mm），
    会被 ``min_move`` 误判成鼠标移动，导致停手后还继续吃刀。切平面在
    ``begin stroke`` 时冻结，之后只随光标在平面内平移。
    """
    converted = ray_to_local(clay, ray)
    if converted is None:
        return None
    origin, direction = converted
    denom = float(direction @ stroke_normal)
    if abs(denom) >= 0.2:
        distance = float(((stroke_origin - origin) @ stroke_normal) / denom)
        if distance <= 0.0:
            return None
        return origin + distance * direction
    # 视线与切平面接近平行时直接求交会跑飞；改求视平面交点，
    # 再沿笔画法线投影回切平面，保证光标始终在固定平面上。
    denom_view = float(direction @ view_normal)
    if abs(denom_view) < 1e-6:
        return None
    distance = float(((stroke_origin - origin) @ view_normal) / denom_view)
    if distance <= 0.0:
        return None
    raw = origin + distance * direction
    return raw - float((raw - stroke_origin) @ stroke_normal) * stroke_normal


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
    report["hover_knife"] = rack.set_pointer(knife_point)
    _capture(scene, output, "02-hover-knife")

    report["selected_knife"] = rack.select("knife")
    _capture(scene, output, "03-knife-selected")

    if "rough" in positions:
        rough_point = positions["rough"]
        report["hover_rough"] = rack.set_pointer(rough_point)
        _capture(scene, output, "04-hover-rough")

        report["selected_rough"] = rack.select("rough")
        _capture(scene, output, "05-rough-selected")

    detail_point = positions["detail"]
    report["hover_detail"] = rack.set_pointer(detail_point)
    _capture(scene, output, "06-hover-detail")

    report["selected_detail"] = rack.select("detail")
    _capture(scene, output, "07-detail-selected")

    rack.set_pointer(None)
    rack.release()
    report["released"] = rack.selected is None
    _capture(scene, output, "08-released")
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
    parser.add_argument("--brush-radius", type=float, default=None,
                        help="initial cutter radius in metres")
    parser.add_argument("--brush-strength", type=float, default=None,
                        help="initial smoothing strength in [0, 1]")
    parser.add_argument("--shave-depth", type=float, default=None,
                        help="削刀每笔画深度 in metres（默认 3 mm）")
    parser.add_argument("--cap-segments", type=int, default=24,
                        help="端面同心环数量；太小会在顶面留下放射状刻痕")
    parser.add_argument("--no-cleanup", action="store_true",
                        help="关闭笔画结束时的尖刺/超长三角片清理（最大保留细节）")
    parser.add_argument("--radial-segments", type=int, default=144)
    parser.add_argument("--height-segments", type=int, default=72)
    args = parser.parse_args()
    cleanup_enabled = not args.no_cleanup

    if args.shave_depth is not None:
        TOOL_CONFIG["rough"]["thickness"] = float(
            np.clip(args.shave_depth, 0.0002, 0.012)
        )
    if args.brush_radius is not None:
        tuned_radius = float(np.clip(args.brush_radius, 0.003, 0.020))
        TOOL_CONFIG["knife"]["radius"] = tuned_radius
        TOOL_CONFIG["rough"]["radius"] = tuned_radius

    clay = ClayMesh(
        radial_segments=args.radial_segments,
        height_segments=args.height_segments,
        cap_segments=args.cap_segments,
    )
    pose = np.eye(4)
    pose[:3, 3] = [0.0, -0.18 + clay.height / 2.0, -0.50]
    clay.set_pose(pose)
    scene = Scene(
        window_name="Tool rack | 1 knife 2 shave 3 detail | click take | hold left on clay | Q quit",
        clay=clay,
        focus_distance=0.50,
        look_at_y=0.15,
        first_person=args.view == "first",
        show_tool_rack=False,
    )
    rack = ToolRack(
        scene.vis,
        table_top=0.18,
        table_center_z=0.55,
        mat_offset_z=0.08,
    )
    rack.add()
    topology = Topology(clay.vertices_local, clay.triangles)
    edge_dirs, edge_scales, edge_face_a, edge_face_b = sharp_edge_offsets(
        clay.vertices_local, clay.triangles
    )
    initial_vertices = clay.vertices_local
    edge_lengths = np.linalg.norm(
        initial_vertices[topology.edges[:, 0]]
        - initial_vertices[topology.edges[:, 1]],
        axis=1,
    )
    median_edge = float(np.median(edge_lengths))
    knife_config = TOOL_CONFIG["knife"]
    brush = {
        "tool": "carve",
        "tool_name": "knife",
        "kind": knife_config["kind"],
        "radius": float(
            np.clip(
                args.brush_radius
                if args.brush_radius is not None
                else knife_config["radius"],
                0.003,
                0.020,
            )
        ),
        "strength": float(
            np.clip(
                args.brush_strength
                if args.brush_strength is not None
                else knife_config["strength"],
                0.05,
                1.0,
            )
        ),
        "down": False,
        "stroke_id": 0,
        "stroke_start": None,
        "last": time.perf_counter(),
        "locked_camera": None,
        "sampler": StrokeSampler(
            spacing_factor=0.25, min_spacing_m=0.0008, max_stamps_per_step=128
        ),
        "max_stroke": knife_config["max_stroke"],
        "thickness": float(knife_config.get("thickness", 0.0012)),
        "min_move": 0.0004,
        # 笔画参考系：开始雕刻时冻结，用于区分“鼠标移动”和“曲面被压后退”。
        "stroke_origin": None,
        "stroke_normal": None,
        "stroke_normals": None,
        "stroke_hit_edge": False,
        "stroke_carved": False,
        "stroke_tool": None,
        "view_normal": None,
        "cursor_local": None,
    }

    try:
        if args.verify_dir:
            verify(scene, rack, args.verify_dir)
            return

        print(
            "mouse: move to hover; click a tool to take; hold left over clay to carve; "
            "right-click release\n"
            "keys: 1 knife(sphere) | 2 shave(flat) | 3 detail(sphere) | "
            "0 release | S carve/smooth | [ ] cutter radius | , . shave depth | "
            "L cleanup on/off | R reset | A/F turn clay | V view | Q quit"
        )

        positions = rack.tool_positions()
        pointer_radius = 0.0055
        pointer = o3d.geometry.TriangleMesh.create_sphere(
            pointer_radius, resolution=12
        )
        pointer.paint_uniform_color([0.20, 0.90, 0.45])
        pointer.compute_vertex_normals()
        pointer_added = False
        probe = None if args.no_mouse else MouseProbe(
            scene, rack.top_y + 0.022, scene.vis.get_window_name()
        )

        def show_pointer(point, lift: float = 0.006) -> None:
            nonlocal pointer_added, pointer_radius
            if point is None:
                if pointer_added:
                    scene.vis.remove_geometry(pointer, reset_bounding_box=False)
                    pointer_added = False
                return
            target_radius = float(brush["radius"])
            if abs(target_radius - pointer_radius) > 1e-9:
                pointer.scale(
                    target_radius / pointer_radius,
                    center=pointer.get_center(),
                )
                pointer_radius = target_radius
            target = np.array(
                [point[0], point[1] + lift, point[2]], dtype=np.float64
            )
            if not pointer_added:
                scene.vis.add_geometry(pointer, reset_bounding_box=False)
                pointer.translate(target, relative=True)
                pointer_added = True
            else:
                pointer.translate(target - np.asarray(pointer.get_center()))
            scene.vis.update_geometry(pointer)

        def use_tool(name: str) -> None:
            config = TOOL_CONFIG[name]
            rack.select(name)
            brush["tool_name"] = name
            brush["radius"] = float(np.clip(config["radius"], 0.003, 0.020))
            brush["strength"] = float(np.clip(config["strength"], 0.05, 1.0))
            brush["kind"] = config["kind"]
            brush["max_stroke"] = config["max_stroke"]
            brush["thickness"] = float(config.get("thickness", 0.0012))
            if brush["kind"] == "sphere":
                brush["max_stroke"] = max(
                    brush["max_stroke"], brush["radius"] + 0.002
                )
            else:
                brush["max_stroke"] = max(
                    brush["max_stroke"], 1.6 * brush["thickness"] + 0.002
                )
            depth = (
                f", depth {brush['thickness'] * 1000:.1f} mm"
                if config["kind"] == "flat"
                else ""
            )
            print(
                f"selected: {name} ({config['label']}) "
                f"radius {brush['radius'] * 1000:.1f} mm, "
                f"strength {brush['strength']:.2f}{depth}"
            )

        def pick_callback(name: str):
            def callback(vis) -> bool:
                if rack.selected and rack.selected != name:
                    rack.end_hold()
                use_tool(name)
                return False
            return callback

        def stop_brush() -> None:
            brush["down"] = False
            brush["stroke_start"] = None
            brush["locked_camera"] = None
            brush["stroke_origin"] = None
            brush["stroke_normal"] = None
            brush["stroke_normals"] = None
            brush["stroke_hit_edge"] = False
            brush["stroke_carved"] = False
            brush["stroke_tool"] = None
            brush["view_normal"] = None
            brush["cursor_local"] = None
            brush["sampler"].end()

        def finish_stroke() -> None:
            """笔画结束时只处理“异常”几何，正常的小刀痕不动。

            * 长度超过中位边长 2 倍的三角形边：松弛它的端点，消除拉伸尖刺；
            * 离邻居均值很远、且孤立的顶点：松弛尖刺。
            正常细节的边长和曲率都在阈值内，不会被平滑。
            """
            nonlocal edge_dirs, edge_scales, edge_face_a, edge_face_b
            if (
                brush["down"]
                and brush["stroke_carved"]
                and brush["stroke_start"] is not None
                and cleanup_enabled
            ):
                before = clay.vertices_local
                cleaned = long_edge_cleanup(
                    before, topology, median_edge
                )
                # 细节笔刀的小凹槽本身就是“离邻居均值较远”的形状，
                # 不能被尖刺检测抹掉；只有它削到尖锐棱边、需要处理
                # 双平面塌陷时才启用尖刺清理。
                if (
                    brush["stroke_tool"] != "detail"
                    or brush["stroke_hit_edge"]
                ):
                    cleaned = spike_cleanup(
                        cleaned, topology, median_edge
                    )
                if not np.array_equal(cleaned, before):
                    scene.update_clay(cleaned)
                if brush["stroke_hit_edge"]:
                    # 棱边被削圆后尖锐度下降，重新计算，避免后续
                    # 笔画还按旧的 90° 棱边去双平面切削。
                    (
                        edge_dirs,
                        edge_scales,
                        edge_face_a,
                        edge_face_b,
                    ) = sharp_edge_offsets(
                        clay.vertices_local, clay.triangles
                    )
            stop_brush()

        def release_callback(vis) -> bool:
            finish_stroke()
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

        def cleanup_callback(vis) -> bool:
            nonlocal cleanup_enabled
            cleanup_enabled = not cleanup_enabled
            print(f"cleanup: {'on' if cleanup_enabled else 'off'}")
            return False

        def radius_callback(delta: float):
            def callback(vis) -> bool:
                brush["radius"] = float(
                    np.clip(brush["radius"] + delta, 0.003, 0.020)
                )
                # 只改当前这把刀，换刀后各刀保留自己的尺寸。
                TOOL_CONFIG[brush["tool_name"]]["radius"] = brush["radius"]
                if brush["kind"] == "sphere":
                    brush["max_stroke"] = max(
                        brush["max_stroke"], brush["radius"] + 0.002
                    )
                print(
                    f"{TOOL_CONFIG[brush['tool_name']]['label']} radius: "
                    f"{brush['radius'] * 1000:.1f} mm"
                )
                return False
            return callback

        def depth_callback(delta: float):
            def callback(vis) -> bool:
                config = TOOL_CONFIG[brush["tool_name"]]
                if "thickness" not in config:
                    print(
                        f"{config['label']} has no shave depth; "
                        "use [ ] radius or select 削刀"
                    )
                    return False
                depth = float(
                    np.clip(
                        config["thickness"] + delta, 0.0005, 0.012
                    )
                )
                config["thickness"] = depth
                if brush["kind"] == "flat":
                    brush["thickness"] = depth
                    brush["max_stroke"] = max(
                        brush["max_stroke"], 1.6 * depth + 0.002
                    )
                print(f"{config['label']} depth: {depth * 1000:.1f} mm")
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
        scene.vis.register_key_callback(ord("2"), pick_callback("rough"))
        scene.vis.register_key_callback(ord("3"), pick_callback("detail"))
        scene.vis.register_key_callback(ord("0"), release_callback)
        scene.vis.register_key_callback(ord("H"), hover_callback("knife"))
        scene.vis.register_key_callback(ord("J"), hover_callback("rough"))
        scene.vis.register_key_callback(ord("I"), hover_callback("detail"))
        scene.vis.register_key_callback(ord("K"), clear_hover_callback)
        scene.vis.register_key_callback(ord("R"), reset_callback)
        scene.vis.register_key_callback(ord("S"), tool_callback)
        scene.vis.register_key_callback(ord("L"), cleanup_callback)
        scene.vis.register_key_callback(ord("["), radius_callback(-0.0005))
        scene.vis.register_key_callback(ord("]"), radius_callback(0.0005))
        scene.vis.register_key_callback(ord(","), depth_callback(-0.0005))
        scene.vis.register_key_callback(ord("."), depth_callback(0.0005))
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
                if brush["down"] and brush["cursor_local"] is not None:
                    # 雕刻时让绿色球落在真正的球心（笔画切平面上），
                    # 而不是被压后退的射线命中点。
                    pose = clay.pose_scene
                    cutter_center = (
                        pose[:3, :3] @ brush["cursor_local"] + pose[:3, 3]
                    )
                    show_pointer(cutter_center, lift=0.0)
                else:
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
                        use_tool(name)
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
                    finish_stroke()
                if right_pressed and rack.selected:
                    finish_stroke()
                    rack.end_hold()
                    rack.release()
                    print("selected: None")

                if left_pressed and rack.selected and hit is not None:
                    start_pick = local_pick(clay, hit_point, hit_normal, distance)
                    converted_ray = ray_to_local(clay, probe.last_ray)
                    if converted_ray is not None:
                        brush["down"] = True
                        brush["stroke_id"] += 1
                        brush["stroke_start"] = clay.vertices_local.copy()
                        brush["last"] = time.perf_counter()
                        brush["frames"] = 0
                        brush["stroke_origin"] = start_pick.point_local.copy()
                        brush["stroke_normal"] = start_pick.normal_local.copy()
                        brush["stroke_normals"] = topology.vertex_normals(
                            clay.vertices_local
                        )
                        brush["stroke_hit_edge"] = False
                        brush["stroke_carved"] = False
                        brush["stroke_tool"] = brush["tool_name"]
                        brush["view_normal"] = converted_ray[1].copy()
                        brush["cursor_local"] = start_pick.point_local.copy()
                        brush["sampler"].begin(
                            clay.vertices_local,
                            start_pick.point_local,
                            start_pick.normal_local,
                            brush["stroke_id"],
                        )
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
                    cursor = stroke_cursor(
                        clay,
                        probe.last_ray,
                        brush["stroke_origin"],
                        brush["stroke_normal"],
                        brush["view_normal"],
                    )
                    if cursor is None:
                        time.sleep(0.005)
                        continue
                    # 只用光标在固定切平面内的位移判断鼠标移动；曲面被雕刻
                    # 压下去造成的射线交点后退不再算作移动。
                    move = float(
                        np.linalg.norm(cursor - brush["cursor_local"])
                    )
                    if move < brush["min_move"]:
                        time.sleep(0.005)
                        continue
                    segment_start = brush["cursor_local"].copy()
                    stamps = brush["sampler"].step(
                        cursor, brush["stroke_normal"], brush["radius"]
                    )
                    brush["cursor_local"] = cursor.copy()
                    if not stamps:
                        print("stroke ended: invalid hit or jump")
                        finish_stroke()
                    else:
                        dt_each = max(frame_dt / len(stamps), 1e-5)
                        cutter_normals = (
                            brush["stroke_normals"]
                            if brush["tool"] == "carve"
                            else None
                        )
                        for stamp in stamps:
                            if brush["tool"] == "carve":
                                # 球/胶囊刀口扫过 segment_start→stamp；切削目标
                                # 固定在同一笔画参考系里，所以重叠与顺序无关。
                                (
                                    new_vertices,
                                    changed,
                                    displacement,
                                    used_edge,
                                ) = ball_cut(
                                    clay.vertices_local,
                                    segment_start,
                                    stamp.point_local,
                                    brush["stroke_normal"],
                                    radius=brush["radius"],
                                    mode=brush["kind"],
                                    thickness=brush["thickness"],
                                    stroke_start=brush["stroke_start"],
                                    max_stroke=brush["max_stroke"],
                                    vertex_normals=cutter_normals,
                                    edge_dirs=edge_dirs,
                                    edge_scales=edge_scales,
                                    edge_face_a=edge_face_a,
                                    edge_face_b=edge_face_b,
                                )
                                if used_edge:
                                    brush["stroke_hit_edge"] = True
                                brush["stroke_carved"] = True
                                segment_start = stamp.point_local.copy()
                                if np.any(changed):
                                    scene.update_clay(new_vertices)
                                    brush["frames"] = brush.get("frames", 0) + 1
                                    if brush["frames"] == 1:
                                        label = (
                                            "scoop"
                                            if brush["kind"] == "sphere"
                                            else "shave"
                                        )
                                        print(
                                            f"{label}: {int(changed.sum())} vertices, "
                                            f"max {displacement * 1000:.2f} mm"
                                        )
                                continue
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
