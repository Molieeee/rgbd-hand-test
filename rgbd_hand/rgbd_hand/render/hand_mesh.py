"""MIT WebXR 连续手部模型；默认哑光白手套，不再拼接球和圆柱。"""
import numpy as np
import open3d as o3d

from .hand_asset import load_hand_asset, deform_hand

HAND_COLOR = np.array([.87, .865, .85])
PINCH_COLOR = np.array([.98, .84, .69])
FLATTEN_COLOR = np.array([.72, .86, .98])


class SolidHandVisual:
    def __init__(self, vis):
        self.vis = vis
        self.added = False
        self.mesh = o3d.geometry.TriangleMesh()
        self._last_points = None
        self._last_pinching = None
        self._last_flattening = None
        self._handedness = None
        self._asset = None

    def add(self):
        if not self.added and len(self.mesh.vertices):
            self.vis.add_geometry(self.mesh, reset_bounding_box=False)
            self.added = True

    def remove(self):
        if self.added:
            self.vis.remove_geometry(self.mesh, reset_bounding_box=False)
            self.added = False

    def update(
        self,
        points_scene,
        pinching=False,
        handedness="right",
        flattening=False,
    ):
        points = np.asarray(points_scene, dtype=float)
        if points.shape != (21, 3) or not np.isfinite(points).all():
            self.remove()
            self._last_points = None
            return False
        if (np.linalg.norm(points[17]-points[5]) < 1e-6
                or np.linalg.norm(points[9]-points[0]) < 1e-6):
            self.remove()
            self._last_points = None
            return False
        handedness = handedness if handedness in ("left", "right") else "right"
        if (self._last_points is not None and np.array_equal(points, self._last_points)
                and pinching == self._last_pinching
                and flattening == self._last_flattening
                and handedness == self._handedness):
            self.add()
            return True
        if handedness != self._handedness:
            self._asset = load_hand_asset(handedness)
            self.mesh.triangles = o3d.utility.Vector3iVector(self._asset["triangles"].copy())
            self._handedness = handedness
        self.mesh.vertices = o3d.utility.Vector3dVector(deform_hand(self._asset, points))
        base_color = FLATTEN_COLOR if flattening else HAND_COLOR
        colors = np.tile(base_color, (len(self._asset["vertices"]), 1))
        if pinching:
            # 柔和的末端提示，保留白手套主体，不把整根手指染成警示色。
            names = ("thumb-phalanx-distal", "thumb-tip", "index-finger-phalanx-distal", "index-finger-tip")
            ids = [self._asset["indices"][name] for name in names]
            amount = np.sum(self._asset["weights"] * np.isin(self._asset["joints"], ids), axis=1)
            colors += amount[:, None] * (PINCH_COLOR-HAND_COLOR)
        self.mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
        self.mesh.compute_vertex_normals()
        self._last_points = points.copy()
        self._last_pinching = pinching
        self._last_flattening = flattening
        self.add()
        self.vis.update_geometry(self.mesh)
        return True
