"""加载本地 MIT WebXR generic-hand，按 21 点在 CPU 上重定向蒙皮。

只读取随项目固定的 GLB 数组，不联网、不执行外部脚本、不引入 glTF 运行依赖。
"""
from functools import lru_cache
from pathlib import Path
import json
import struct

import numpy as np

ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "hand"
CHAINS = (("thumb", (1, 2, 3, 4)), ("index-finger", (5, 6, 7, 8)),
          ("middle-finger", (9, 10, 11, 12)), ("ring-finger", (13, 14, 15, 16)),
          ("pinky-finger", (17, 18, 19, 20)))


def _unit(vector, fallback):
    length = np.linalg.norm(vector)
    return vector / length if length > 1e-9 else np.array(fallback, dtype=float)


def _basis(points):
    forward = _unit(points[9]-points[0], [0, 1, 0])
    across = points[17]-points[5]
    across = across - forward * np.dot(across, forward)
    if np.linalg.norm(across) < 1e-9:
        across = np.cross(forward, [0, 0, 1] if abs(forward[2]) < .9 else [1, 0, 0])
    across = _unit(across, [1, 0, 0])
    return np.column_stack((across, forward, np.cross(across, forward)))


def _align(source, target):
    source, target = _unit(source, [0, 1, 0]), _unit(target, [0, 1, 0])
    cosine = float(np.clip(np.dot(source, target), -1, 1))
    axis = np.cross(source, target)
    if cosine < -.999999:
        ref = np.eye(3)[np.argmin(np.abs(source))]
        axis = _unit(np.cross(source, ref), [1, 0, 0])
        return 2*np.outer(axis, axis)-np.eye(3)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + k + k@k / max(1+cosine, 1e-9)


@lru_cache(maxsize=2)
def load_hand_asset(handedness="right"):
    if handedness not in ("left", "right"):
        raise ValueError("handedness must be left or right")
    blob = (ASSET_DIR / f"{handedness}.glb").read_bytes()
    magic, version, size = struct.unpack_from("<III", blob)
    if magic != 0x46546C67 or version != 2 or size != len(blob):
        raise ValueError("Invalid bundled hand GLB")
    chunks, offset = {}, 12
    while offset < len(blob):
        length, kind = struct.unpack_from("<II", blob, offset)
        offset += 8
        chunks[kind] = blob[offset:offset+length]
        offset += length
    doc = json.loads(chunks[0x4E4F534A])
    binary = chunks[0x004E4942]

    def array(index):
        accessor = doc["accessors"][index]
        view = doc["bufferViews"][accessor["bufferView"]]
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[accessor["componentType"]])
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[accessor["type"]]
        stride = view.get("byteStride", dtype.itemsize*width)
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        values = np.ndarray((accessor["count"], width), dtype=dtype, buffer=binary,
                            offset=start, strides=(stride, dtype.itemsize)).copy()
        return values

    primitive = doc["meshes"][0]["primitives"][0]
    attributes = primitive["attributes"]
    vertices = array(attributes["POSITION"]).astype(float)
    triangles = array(primitive["indices"]).reshape(-1, 3).astype(np.int32)
    joints = array(attributes["JOINTS_0"]).astype(np.int32)
    weights = array(attributes["WEIGHTS_0"]).astype(float)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    skin = doc["skins"][0]
    names = [doc["nodes"][node]["name"] for node in skin["joints"]]
    inverse_bind = array(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    positions = np.linalg.inv(inverse_bind)[:, :3, 3]
    indices = {name: i for i, name in enumerate(names)}
    reference = np.zeros((21, 3))
    reference[0] = positions[indices["wrist"]]
    for name, chain in CHAINS:
        labels = (["metacarpal", "phalanx-proximal", "phalanx-distal", "tip"] if name == "thumb"
                  else ["phalanx-proximal", "phalanx-intermediate", "phalanx-distal", "tip"])
        for point, label in zip(chain, labels):
            reference[point] = positions[indices[f"{name}-{label}"]]
    data = {"vertices": vertices, "triangles": triangles, "joints": joints, "weights": weights,
            "positions": positions, "indices": indices, "reference": reference}
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    return data


def deform_hand(asset, points):
    """线性蒙皮，连续原始表面随 21 点姿态变形；额外掌骨由掌部基变换估计。"""
    rest = asset["reference"]
    source_basis, target_basis = _basis(rest), _basis(points)
    width_scale = float(np.clip(np.linalg.norm(points[17]-points[5]) / np.linalg.norm(rest[17]-rest[5]), .3, 2.5))
    length_scale = float(np.clip(np.linalg.norm(points[9]-points[0]) / np.linalg.norm(rest[9]-rest[0]), .3, 2.5))
    global_rotation = target_basis @ source_basis.T
    palm_matrix = target_basis @ np.diag([width_scale, length_scale, width_scale]) @ source_basis.T
    positions = asset["positions"]
    matrices = np.tile(palm_matrix, (len(positions), 1, 1))
    targets = (positions-rest[0]) @ palm_matrix.T + points[0]
    for name, chain in CHAINS:
        labels = (["metacarpal", "phalanx-proximal", "phalanx-distal", "tip"] if name == "thumb"
                  else ["phalanx-proximal", "phalanx-intermediate", "phalanx-distal", "tip"])
        for step, (point, label) in enumerate(zip(chain, labels)):
            start, end = (chain[step], chain[step+1]) if step < 3 else (chain[2], chain[3])
            source_direction = _unit(rest[end]-rest[start], [0, 1, 0])
            target_direction = points[end]-points[start]
            segment_scale = np.clip(np.linalg.norm(target_direction) / np.linalg.norm(rest[end]-rest[start]),
                                    width_scale*.35, width_scale*2.2)
            rotation = _align(global_rotation @ source_direction, target_direction) @ global_rotation
            stretch = width_scale*np.eye(3) + (segment_scale-width_scale)*np.outer(source_direction, source_direction)
            index = asset["indices"][f"{name}-{label}"]
            matrices[index] = rotation @ stretch
            targets[index] = points[point]
    translations = targets - np.einsum("nij,nj->ni", matrices, positions)
    joints = asset["joints"]
    transformed = np.einsum("nkij,nj->nki", matrices[joints], asset["vertices"]) + translations[joints]
    return np.sum(transformed * asset["weights"][:, :, None], axis=1)


def demo_hand_points(pinching=False, handedness="right"):
    """使用资产本身的解剖比例生成演示姿态，避免将长直杆比例带入新模型。"""
    if handedness not in ("left", "right"):
        raise ValueError("handedness must be left or right")
    rest = load_hand_asset("right")["reference"]
    rotation = np.diag([1., -1., -1.]) @ _basis(rest).T
    points = (rest-rest[0]) @ rotation.T * .74
    # 放松的指节弧度保留各骨段长度；只作用于演示夹具。
    for _, chain in CHAINS[1:]:
        original = points[list(chain)].copy()
        for step in range(1, 4):
            angle = .25 * step
            curl = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)],
                             [0, np.sin(angle), np.cos(angle)]])
            points[chain[step]] = points[chain[step-1]] + curl @ (original[step]-original[step-1])
    points += [-.16, .16, .48]
    if pinching:
        goal = points[5] + [-.012, -.018, .008]
        for chain, offset in (((5, 6, 7, 8), [.0015, 0, 0]), ((1, 2, 3, 4), [-.0015, 0, 0])):
            pose = points[list(chain)].copy()
            lengths = np.linalg.norm(np.diff(pose, axis=0), axis=1)
            if chain[0] == 5:
                # 为食指指定朝掌心弯曲的初始方向，避免求解折回穿过指根。
                pose[1:3, 2] += .025
            origin = pose[0].copy()
            target = goal + offset
            for _ in range(24):
                pose[-1] = target
                for i in range(2, -1, -1):
                    pose[i] = pose[i+1] + lengths[i]*_unit(pose[i]-pose[i+1], [0, 1, 0])
                pose[0] = origin
                for i in range(3):
                    pose[i+1] = pose[i] + lengths[i]*_unit(pose[i+1]-pose[i], [0, -1, 0])
            points[list(chain)] = pose
    # 手掌侧向泥坯，避免五指正对观察者的标本式展示。
    angle = -.85
    turn = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                     [-np.sin(angle), 0, np.cos(angle)]])
    points = (points-points[0]) @ turn.T + points[0]
    if handedness == "left":
        points[:, 0] *= -1
    return points
