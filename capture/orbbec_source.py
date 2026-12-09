"""Orbbec Gemini / Astra RGB-D camera backend.

The public project interface intentionally hides the vendor SDK details:
``read()`` always returns a :class:`capture.base.Frame` whose color image is
BGR, whose depth image is millimetres aligned to the color pixels, and whose
``K`` belongs to the color camera.

The SDK exposes different stream profiles on different camera models and
firmware versions. This backend therefore negotiates profiles at runtime
instead of hard-coding a resolution. Hardware D2C is preferred; if it cannot
be started, auto mode restarts the pipeline with an SDK ``AlignFilter``.
RLE-compressed depth (the Gemini 2 default) is decoded with the SDK's
recommended ``DisparityTransform`` before units and intrinsics are applied.

The tested interpreter/environment for this repository is::

    D:\大三\3D视觉课程\lab3_exp\Scripts\python.exe

It contains ``pyorbbecsdk2==2.1.2``. The module can also be run directly to
enumerate devices or capture one RGB-D frame::

    python -m capture.orbbec_source --list
    python -m capture.orbbec_source --probe --width 640 --height 480
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .base import Frame


RAW_DEPTH_FORMATS = {"Y16", "Z16", "Y12C4"}
SUPPORTED_DEPTH_FORMATS = RAW_DEPTH_FORMATS | {"RLE"}
SUPPORTED_COLOR_FORMATS = {
    "RGB",
    "RGB888",
    "BGR",
    "BGR888",
    "RGBA",
    "BGRA",
    "MJPG",
    "YUYV",
    "YUY2",
    "UYVY",
    "NV12",
    "NV21",
    "I420",
    "Y8",
    "GRAY",
}


class OrbbecSourceError(RuntimeError):
    """A camera setup or frame-conversion failure with a user-facing message."""


def _load_sdk():
    try:
        import pyorbbecsdk as ob
    except ImportError as exc:
        raise OrbbecSourceError(
            "未找到 pyorbbecsdk2。请使用已安装 SDK 的环境运行，例如 "
            r"D:\大三\3D视觉课程\lab3_exp\Scripts\python.exe，"
            "或先执行 `pip install pyorbbecsdk2==2.1.2`。"
        ) from exc
    return ob


def _enum_name(value) -> str:
    name = getattr(value, "name", None)
    if name:
        return str(name)
    return str(value).split(".")[-1]


def _profile_attr(profile, name: str, default=None):
    getter = getattr(profile, f"get_{name}", None)
    if getter is None:
        return default
    try:
        return getter()
    except Exception:
        return default


def _video_profiles(profile_list) -> list:
    """Return only video profiles from an SDK StreamProfileList."""
    count = profile_list.get_count()
    profiles = []
    for index in range(count):
        profile = profile_list.get_stream_profile_by_index(index)
        try:
            is_video = profile.is_video_stream_profile()
        except Exception:
            is_video = True
        if not is_video:
            continue
        try:
            profile = profile.as_video_stream_profile()
        except Exception:
            pass
        profiles.append(profile)
    return profiles


def _profile_text(profile) -> str:
    width = int(_profile_attr(profile, "width", 0) or 0)
    height = int(_profile_attr(profile, "height", 0) or 0)
    fps = int(_profile_attr(profile, "fps", 0) or 0)
    fmt = _enum_name(_profile_attr(profile, "format", "UNKNOWN"))
    return f"{width}x{height}@{fps} {fmt}"


def _profile_score(profile, width: int, height: int, fps: int) -> tuple:
    """Rank a profile using requested dimensions, format, and frame rate."""
    pw = int(_profile_attr(profile, "width", 0) or 0)
    ph = int(_profile_attr(profile, "height", 0) or 0)
    pf = int(_profile_attr(profile, "fps", 0) or 0)
    fmt = _enum_name(_profile_attr(profile, "format", "UNKNOWN"))

    color_rank = {
        "RGB": 0,
        "BGR": 1,
        "MJPG": 2,
        "YUYV": 3,
        "YUY2": 3,
        "UYVY": 4,
        "NV12": 5,
        "NV21": 6,
        "I420": 7,
        "Y8": 8,
        "GRAY": 8,
    }
    depth_rank = {
        "Y16": 0,
        "Z16": 0,
        "Y12C4": 1,
        "Y14": 2,
        "Y12": 3,
        "Y11": 4,
        "Y10": 5,
        "RLE": 10,
    }
    rank = color_rank if fmt in color_rank else depth_rank
    if pw <= 0 or ph <= 0:
        return (9, 9, 9, 9, 9)

    exact = 0 if (pw, ph) == (width, height) else 1
    target_ratio = max(float(width), 1.0) / max(float(height), 1.0)
    ratio_error = abs((pw / ph) / target_ratio - 1.0)
    area_error = abs(np.log(max(pw * ph, 1) / max(width * height, 1)))
    fps_error = abs(pf - fps) / max(fps, 1)
    return (exact, ratio_error, area_error, rank.get(fmt, 20), fps_error)


def _intrinsic_matrix(intr) -> np.ndarray:
    fx = float(getattr(intr, "fx", 0.0))
    fy = float(getattr(intr, "fy", 0.0))
    cx = float(getattr(intr, "cx", 0.0))
    cy = float(getattr(intr, "cy", 0.0))
    if not np.isfinite([fx, fy, cx, cy]).all() or fx <= 0 or fy <= 0:
        raise OrbbecSourceError(
            f"相机返回了无效内参: fx={fx}, fy={fy}, cx={cx}, cy={cy}"
        )
    return np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _frame_bytes(frame) -> np.ndarray:
    data = frame.get_data()
    if isinstance(data, np.ndarray):
        return np.ascontiguousarray(data).reshape(-1)
    return np.frombuffer(data, dtype=np.uint8)


def _numeric_frame_array(frame, dtype) -> np.ndarray:
    data = frame.get_data()
    if isinstance(data, np.ndarray):
        if data.dtype == dtype:
            return np.ascontiguousarray(data).reshape(-1)
        if data.dtype == np.uint8:
            return np.ascontiguousarray(data).view(dtype).reshape(-1)
    try:
        return np.frombuffer(data, dtype=dtype)
    except TypeError:
        return np.frombuffer(memoryview(data), dtype=dtype)


def _color_to_bgr(frame) -> np.ndarray:
    """Convert the color formats supported by current Orbbec profiles."""
    height = int(frame.get_height())
    width = int(frame.get_width())
    fmt = _enum_name(frame.get_format())
    data = _frame_bytes(frame)

    if fmt in {"RGB", "RGB888"}:
        image = data[:height * width * 3].reshape(height, width, 3)
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if fmt in {"BGR", "BGR888"}:
        return data[:height * width * 3].reshape(height, width, 3).copy()
    if fmt == "RGBA":
        image = data[:height * width * 4].reshape(height, width, 4)
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    if fmt == "BGRA":
        image = data[:height * width * 4].reshape(height, width, 4)
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if fmt == "MJPG":
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise OrbbecSourceError("彩色帧是 MJPG，但 OpenCV 解码失败")
        return image
    if fmt in {"YUYV", "YUY2"}:
        image = data[:height * width * 2].reshape(height, width, 2)
        return cv2.cvtColor(image, cv2.COLOR_YUV2BGR_YUYV)
    if fmt == "UYVY":
        image = data[:height * width * 2].reshape(height, width, 2)
        return cv2.cvtColor(image, cv2.COLOR_YUV2BGR_UYVY)
    if fmt in {"NV12", "NV21"}:
        yuv = data[:height * width * 3 // 2].reshape(height * 3 // 2, width)
        code = cv2.COLOR_YUV2BGR_NV12 if fmt == "NV12" else cv2.COLOR_YUV2BGR_NV21
        return cv2.cvtColor(yuv, code)
    if fmt == "I420":
        yuv = data[:height * width * 3 // 2].reshape(height * 3 // 2, width)
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
    if fmt in {"Y8", "GRAY"}:
        image = data[:height * width].reshape(height, width)
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    raise OrbbecSourceError(f"暂不支持 Orbbec 彩色格式 {fmt}")


def _depth_to_mm(frame) -> np.ndarray:
    """Convert an aligned depth frame to uint16 millimetres."""
    height = int(frame.get_height())
    width = int(frame.get_width())
    fmt = _enum_name(frame.get_format())
    if fmt not in RAW_DEPTH_FORMATS:
        raise OrbbecSourceError(
            f"深度帧格式 {fmt} 尚未解压；当前接口需要 Y16/Z16/Y12C4 原始深度"
        )
    raw = _numeric_frame_array(frame, np.uint16)
    expected = height * width
    if raw.size < expected:
        raise OrbbecSourceError(
            f"深度帧大小不足: 得到 {raw.size} 个 uint16，期望 {expected}"
        )
    raw = raw[:expected].reshape(height, width)
    try:
        scale = float(frame.get_depth_scale())
    except Exception:
        scale = 1.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    depth_mm = raw.astype(np.float32) * scale
    return np.clip(np.rint(depth_mm), 0, 65535).astype(np.uint16)


class OrbbecSource:
    """Depth-camera source with automatic stream-profile negotiation."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        align_mode: str = "auto",
        device_serial: Optional[str] = None,
        timeout_ms: int = 1000,
        startup_timeout_ms: int = 4000,
        sdk=None,
    ):
        self.ob = sdk or _load_sdk()
        self._closed = True
        self._device_serial = device_serial
        self._timeout_ms = max(100, int(timeout_ms))
        self._startup_timeout_ms = max(self._timeout_ms, int(startup_timeout_ms))
        self._requested = (max(1, int(width)), max(1, int(height)), max(1, int(fps)))
        self._started_at = time.monotonic()
        self._last_timestamp_ms = -1
        self._first_frame: Optional[Frame] = None
        self._align_filter = None
        self._depth_transform = None
        self._color_profile = None
        self._depth_profile = None
        self.pipeline = None
        self.context = None
        self.device = None
        self.device_info = None
        self.camera_param = None
        self.actual_align_mode = ""
        self._K: Optional[np.ndarray] = None

        if align_mode not in {"auto", "hw", "sw"}:
            raise ValueError("align_mode 必须是 auto、hw 或 sw")
        requested_align = align_mode

        try:
            self.context = self.ob.Context()
            devices = self.context.query_devices()
            self.device = self._select_device(devices)
            self.device_info = self.device.get_device_info()
            self.device_name = str(self.device_info.get_name())
            self.serial_number = str(self.device_info.get_serial_number())
            self.connection_type = str(self.device_info.get_connection_type())

            hardware_error = None
            if requested_align in {"auto", "hw"}:
                pair = self._select_hardware_pair()
                if pair is not None:
                    try:
                        self._start_pipeline("hw", *pair)
                        self._first_frame = self._wait_initial_frame()
                    except Exception as exc:
                        hardware_error = exc
                        self._stop_pipeline()
                elif requested_align == "hw":
                    raise OrbbecSourceError(
                        "相机的彩色流没有可匹配的硬件 D2C 深度流；"
                        "请改用 --orbbec-align sw 或 auto。"
                    )

            if self._first_frame is None:
                if requested_align == "hw":
                    raise OrbbecSourceError(
                        f"硬件 D2C 启动失败: {hardware_error}"
                    ) from hardware_error
                self._start_pipeline("sw", *self._select_software_pair())
                self._first_frame = self._wait_initial_frame()

            self._closed = False
            descriptor = (
                f"{self.device_name} [{self.serial_number}, {self.connection_type}] "
                f"color={_profile_text(self._color_profile)} "
                f"depth={_profile_text(self._depth_profile)} "
                f"align={self.actual_align_mode.upper()}"
            )
            self.description = descriptor
            print(f"Orbbec RGB-D 已连接: {descriptor}", flush=True)
        except Exception:
            self._stop_pipeline()
            self._closed = True
            raise

    def _select_device(self, devices):
        count = int(devices.get_count())
        if count <= 0:
            raise OrbbecSourceError(
                "没有检测到 Orbbec 相机。请检查 USB 3.0 连接、驱动和占用情况；"
                "可运行 `python -m capture.orbbec_source --list` 复查。"
            )
        if self._device_serial:
            try:
                return devices.get_device_by_serial_number(self._device_serial)
            except Exception as exc:
                serials = []
                for index in range(count):
                    try:
                        serials.append(
                            str(devices.get_device_serial_number_by_index(index))
                        )
                    except Exception:
                        pass
                raise OrbbecSourceError(
                    f"未找到序列号 {self._device_serial!r} 的相机；"
                    f"当前设备序列号: {serials or '未知'}"
                ) from exc
        return devices.get_device_by_index(0)

    def _device_pipeline(self):
        return self.ob.Pipeline(self.device)

    def _select_hardware_pair(self):
        pipeline = self._device_pipeline()
        colors = _video_profiles(
            pipeline.get_stream_profile_list(self.ob.OBSensorType.COLOR_SENSOR)
        )
        best = None
        best_score = None
        for color in colors:
            color_format = _enum_name(_profile_attr(color, "format", ""))
            if color_format not in SUPPORTED_COLOR_FORMATS:
                continue
            try:
                depths = _video_profiles(
                    pipeline.get_d2c_depth_profile_list(
                        color, self.ob.OBAlignMode.HW_MODE
                    )
                )
            except Exception:
                continue
            depths = [
                profile for profile in depths
                if _enum_name(_profile_attr(profile, "format", ""))
                in SUPPORTED_DEPTH_FORMATS
            ]
            color_score = _profile_score(color, *self._requested)
            for depth in depths:
                depth_score = _profile_score(depth, *self._requested)
                score = color_score + depth_score
                if best_score is None or score < best_score:
                    best = (color, depth)
                    best_score = score
        return best

    def _select_software_pair(self):
        pipeline = self._device_pipeline()
        colors = _video_profiles(
            pipeline.get_stream_profile_list(self.ob.OBSensorType.COLOR_SENSOR)
        )
        depths = _video_profiles(
            pipeline.get_stream_profile_list(self.ob.OBSensorType.DEPTH_SENSOR)
        )
        depths = [
            profile for profile in depths
            if _enum_name(_profile_attr(profile, "format", ""))
            in SUPPORTED_DEPTH_FORMATS
        ]
        colors = [
            profile for profile in colors
            if _enum_name(_profile_attr(profile, "format", ""))
            in SUPPORTED_COLOR_FORMATS
        ]
        if not colors or not depths:
            raise OrbbecSourceError(
                "相机没有同时提供可用的彩色流和深度流"
                "（Y16/Z16/Y12C4/RLE）；请检查深度工作模式或固件。"
            )
        color = min(colors, key=lambda p: _profile_score(p, *self._requested))
        depth = min(depths, key=lambda p: _profile_score(p, *self._requested))
        return color, depth

    def _start_pipeline(self, mode: str, color_profile, depth_profile) -> None:
        pipeline = self._device_pipeline()
        config = self.ob.Config()
        self._depth_transform = None
        if _enum_name(_profile_attr(depth_profile, "format", "")) == "RLE":
            self._depth_transform = self._find_recommended_depth_transform()
        config.enable_stream(color_profile)
        config.enable_stream(depth_profile)
        try:
            aggregate = self.ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE
            config.set_frame_aggregate_output_mode(aggregate)
        except Exception:
            pass

        align_filter = None
        if mode == "hw":
            config.set_align_mode(self.ob.OBAlignMode.HW_MODE)
        else:
            align_filter = self.ob.AlignFilter(
                align_to_stream=self.ob.OBStreamType.COLOR_STREAM
            )

        try:
            pipeline.enable_frame_sync()
        except Exception:
            pass

        try:
            pipeline.start(config)
        except Exception:
            try:
                pipeline.stop()
            except Exception:
                pass
            raise

        self.pipeline = pipeline
        self._color_profile = color_profile
        self._depth_profile = depth_profile
        self._align_filter = align_filter
        self.actual_align_mode = mode
        self.camera_param = None
        self._K = None

    def _stop_pipeline(self) -> None:
        pipeline = self.pipeline
        self.pipeline = None
        self._align_filter = None
        if pipeline is not None:
            try:
                pipeline.stop()
            except Exception:
                pass

    def _read_once(self, timeout_ms: Optional[int] = None) -> Optional[Frame]:
        if self.pipeline is None:
            raise OrbbecSourceError("Orbbec 数据流尚未启动")
        frames = self.pipeline.wait_for_frames(
            self._timeout_ms if timeout_ms is None else int(timeout_ms)
        )
        if frames is None:
            return None

        if self._align_filter is not None:
            frames = self._align_filter.process(frames)
            if frames is None:
                return None

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if color_frame is None or depth_frame is None:
            return None

        color = _color_to_bgr(color_frame)
        depth_frame = self._decode_rle_depth(depth_frame)
        depth = _depth_to_mm(depth_frame)
        if depth.shape != color.shape[:2]:
            raise OrbbecSourceError(
                "深度帧未对齐到彩色帧："
                f"depth={depth.shape[1]}x{depth.shape[0]}, "
                f"color={color.shape[1]}x{color.shape[0]}"
            )

        if self._K is None:
            self._K = self._resolve_intrinsic(color_frame)

        now_ms = int((time.monotonic() - self._started_at) * 1000)
        timestamp_ms = max(self._last_timestamp_ms + 1, now_ms)
        self._last_timestamp_ms = timestamp_ms
        return Frame(
            color=color,
            depth=depth,
            K=self._K.copy(),
            timestamp_ms=timestamp_ms,
        )

    def _decode_rle_depth(self, depth_frame):
        """Decompress an RLE depth frame through the SDK filter chain."""
        fmt = _enum_name(depth_frame.get_format())
        if fmt != "RLE":
            return depth_frame
        transform = self._get_disparity_transform()
        try:
            decoded = transform.process(depth_frame)
        except Exception as exc:
            raise OrbbecSourceError(
                f"RLE 深度帧解压失败: {exc}"
            ) from exc
        if decoded is None:
            raise OrbbecSourceError("RLE 深度帧解压后没有返回有效帧")
        return decoded

    def _get_disparity_transform(self):
        if self._depth_transform is not None:
            return self._depth_transform
        self._depth_transform = self._find_recommended_depth_transform()
        if self._depth_transform is not None:
            return self._depth_transform
        raise OrbbecSourceError(
            "深度流为 RLE 压缩，但相机没有提供官方推荐"
            "DisparityTransform 滤波器；请检查 SDK/固件版本"
        )

    def _find_recommended_depth_transform(self):
        try:
            sensor = self.device.get_sensor(self.ob.OBSensorType.DEPTH_SENSOR)
            for candidate in sensor.get_recommended_filters():
                try:
                    if not candidate.is_disparity_transform_filter():
                        continue
                    candidate.enable(True)
                except Exception:
                    continue
                self._depth_transform = candidate
                return self._depth_transform
        except Exception:
            pass
        return None

    def _resolve_intrinsic(self, color_frame) -> np.ndarray:
        if self.camera_param is None:
            try:
                self.camera_param = self.pipeline.get_camera_param()
            except Exception:
                self.camera_param = None
        if self.camera_param is not None:
            try:
                return _intrinsic_matrix(self.camera_param.rgb_intrinsic)
            except Exception:
                pass
        try:
            profile = color_frame.get_stream_profile().as_video_stream_profile()
            return _intrinsic_matrix(profile.get_intrinsic())
        except Exception as exc:
            raise OrbbecSourceError("无法读取彩色相机内参") from exc

    def _wait_initial_frame(self) -> Frame:
        deadline = time.monotonic() + self._startup_timeout_ms / 1000.0
        last_error = None
        while time.monotonic() < deadline:
            try:
                frame = self._read_once(
                    min(self._timeout_ms, max(100, self._startup_timeout_ms))
                )
                if frame is not None:
                    return frame
            except OrbbecSourceError:
                raise
            except Exception as exc:
                last_error = exc
        detail = f": {last_error}" if last_error is not None else ""
        raise OrbbecSourceError(
            f"相机已打开，但在 {self._startup_timeout_ms} ms 内没有取得"
            f"同步 RGB-D 帧{detail}"
        )

    def read(self) -> Optional[Frame]:
        if self._closed:
            return None
        if self._first_frame is not None:
            frame = self._first_frame
            self._first_frame = None
            return frame
        try:
            frame = self._read_once()
            if frame is not None:
                return frame
            # One SDK timeout is usually transient. Try one more frame before
            # telling the upper layer that the source has ended.
            return self._read_once()
        except OrbbecSourceError:
            raise
        except Exception as exc:
            raise OrbbecSourceError(f"读取 Orbbec RGB-D 帧失败: {exc}") from exc

    def close(self) -> None:
        if not self._closed:
            self._stop_pipeline()
            self._closed = True


def enumerate_orbbec_devices(sdk=None) -> list[dict]:
    """Return a JSON-friendly list of connected Orbbec devices."""
    ob = sdk or _load_sdk()
    context = ob.Context()
    devices = context.query_devices()
    result = []
    for index in range(int(devices.get_count())):
        info = devices.get_device_by_index(index).get_device_info()
        result.append({
            "index": index,
            "name": str(info.get_name()),
            "serial": str(info.get_serial_number()),
            "connection": str(info.get_connection_type()),
            "firmware": str(info.get_firmware_version()),
            "vid": f"0x{int(info.get_vid()):04X}",
            "pid": f"0x{int(info.get_pid()):04X}",
        })
    return result


def _probe(args) -> int:
    source = OrbbecSource(
        width=args.width,
        height=args.height,
        fps=args.fps,
        align_mode=args.align,
        device_serial=args.serial,
    )
    try:
        frame = source.read()
        if frame is None:
            raise OrbbecSourceError("相机没有返回有效帧")
        valid = frame.depth[frame.depth > 0]
        report = {
            "device": source.description,
            "color_shape": list(frame.color.shape),
            "depth_shape": list(frame.depth.shape),
            "depth_unit": "mm",
            "depth_valid_ratio": float(valid.size / frame.depth.size),
            "depth_min_mm": int(valid.min()) if valid.size else None,
            "depth_max_mm": int(valid.max()) if valid.size else None,
            "K": frame.K.tolist(),
            "timestamp_ms": frame.timestamp_ms,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if args.output_dir:
            output = Path(args.output_dir)
            output.mkdir(parents=True, exist_ok=True)
            ok, encoded = cv2.imencode(".png", frame.color)
            if ok:
                (output / "orbbec-color.png").write_bytes(encoded.tobytes())
            np.save(output / "orbbec-depth-mm.npy", frame.depth)
            (output / "orbbec-meta.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"已保存到 {output}")
        return 0
    finally:
        source.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Orbbec RGB-D 设备检查与单帧采集")
    parser.add_argument("--list", action="store_true", help="只列出已连接设备")
    parser.add_argument("--probe", action="store_true", help="启动相机并读取一组 RGB-D 帧")
    parser.add_argument("--serial", default=None, help="指定设备序列号")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--align", choices=["auto", "hw", "sw"], default="auto")
    parser.add_argument("--output-dir", default=None, help="保存彩色、深度和元数据")
    args = parser.parse_args(argv)

    try:
        if args.list:
            print(json.dumps(enumerate_orbbec_devices(), ensure_ascii=False, indent=2))
            return 0
        return _probe(args)
    except Exception as exc:
        print(f"Orbbec 检查失败: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
