from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from capture.orbbec_source import OrbbecSource, OrbbecSourceError, _color_to_bgr


class _EnumValue:
    def __init__(self, name: str):
        self.name = name

    def __repr__(self):
        return self.name


class _Intrinsic:
    def __init__(self, fx=100.0, fy=110.0, cx=1.0, cy=1.5):
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy


class _Profile:
    def __init__(self, width, height, fps, fmt, intrinsic):
        self._width = width
        self._height = height
        self._fps = fps
        self._format = fmt
        self._intrinsic = intrinsic

    def is_video_stream_profile(self):
        return True

    def as_video_stream_profile(self):
        return self

    def get_width(self):
        return self._width

    def get_height(self):
        return self._height

    def get_fps(self):
        return self._fps

    def get_format(self):
        return self._format

    def get_intrinsic(self):
        return self._intrinsic


class _ProfileList:
    def __init__(self, profiles):
        self._profiles = list(profiles)

    def get_count(self):
        return len(self._profiles)

    def get_stream_profile_by_index(self, index):
        return self._profiles[index]


class _ColorFrame:
    def __init__(self, pixels, profile):
        self._pixels = np.asarray(pixels, dtype=np.uint8)
        self._profile = profile

    def get_height(self):
        if self._pixels.ndim >= 2:
            return self._pixels.shape[0]
        return self._profile.get_height()

    def get_width(self):
        if self._pixels.ndim >= 2:
            return self._pixels.shape[1]
        return self._profile.get_width()

    def get_format(self):
        return self._profile.get_format()

    def get_data(self):
        return self._pixels.reshape(-1)

    def get_stream_profile(self):
        return self._profile


class _DepthFrame:
    def __init__(self, depth, profile, scale=0.1):
        self._depth = np.asarray(depth, dtype=np.uint16)
        self._profile = profile
        self._scale = scale

    def get_height(self):
        return self._depth.shape[0]

    def get_width(self):
        return self._depth.shape[1]

    def get_format(self):
        return self._profile.get_format()

    def get_data(self):
        return self._depth.reshape(-1)

    def get_depth_scale(self):
        return self._scale


class _FrameSet:
    def __init__(self, color, depth):
        self._color = color
        self._depth = depth

    def get_color_frame(self):
        return self._color

    def get_depth_frame(self):
        return self._depth


class _CameraParam:
    def __init__(self, intrinsic):
        self.rgb_intrinsic = intrinsic


class _DeviceInfo:
    def get_name(self):
        return "Gemini 2 Test"

    def get_serial_number(self):
        return "TEST-SN"

    def get_connection_type(self):
        return "USB3.0"

    def get_firmware_version(self):
        return "1.4.87"

    def get_vid(self):
        return 0x2BC5

    def get_pid(self):
        return 0x0670


class _Device:
    def __init__(self, sdk):
        self._sdk = sdk

    def get_device_info(self):
        return _DeviceInfo()

    def get_sensor(self, sensor_type):
        if sensor_type.name != "DEPTH_SENSOR":
            raise RuntimeError("missing depth sensor")
        return _DepthSensor(self._sdk)


class _DeviceList:
    def __init__(self, sdk):
        self._sdk = sdk

    def get_count(self):
        return self._sdk.device_count

    def get_device_by_index(self, index):
        if index >= self._sdk.device_count:
            raise IndexError(index)
        return _Device(self._sdk)

    def get_device_by_serial_number(self, serial):
        if serial != "TEST-SN" or self._sdk.device_count == 0:
            raise RuntimeError("missing serial")
        return _Device(self._sdk)

    def get_device_serial_number_by_index(self, index):
        return "TEST-SN"


class _DepthTransform:
    def __init__(self, sdk):
        self._sdk = sdk

    def is_disparity_transform_filter(self):
        return True

    def enable(self, enabled):
        self._sdk.transform_enabled = enabled

    def process(self, depth_frame):
        self._sdk.transform_calls += 1
        return _DepthFrame(
            depth_frame._depth,
            self._sdk.raw_depth_profile or depth_frame._profile,
            depth_frame._scale,
        )


class _DepthSensor:
    def __init__(self, sdk):
        self._sdk = sdk

    def get_recommended_filters(self):
        if not self._sdk.has_depth_transform:
            return []
        return [_DepthTransform(self._sdk)]


class _Context:
    def __init__(self, sdk):
        self._sdk = sdk

    def query_devices(self):
        return _DeviceList(self._sdk)


class _Config:
    def __init__(self):
        self.align_mode = None
        self.aggregate_mode = None
        self.enabled = []

    def enable_stream(self, profile):
        self.enabled.append(profile)

    def set_frame_aggregate_output_mode(self, mode):
        self.aggregate_mode = mode

    def set_align_mode(self, mode):
        self.align_mode = mode


class _AlignFilter:
    def __init__(self, sdk, align_to_stream):
        self._sdk = sdk
        self.align_to_stream = align_to_stream

    def process(self, frames):
        self._sdk.align_calls += 1
        return frames


class _Pipeline:
    def __init__(self, sdk, device):
        self._sdk = sdk
        self._device = device
        self.config = None
        self.stopped = False

    def get_stream_profile_list(self, sensor_type):
        if sensor_type.name == "COLOR_SENSOR":
            return _ProfileList(self._sdk.color_profiles)
        return _ProfileList(self._sdk.depth_profiles)

    def get_d2c_depth_profile_list(self, color_profile, align_mode):
        if not self._sdk.hw_supported:
            return _ProfileList([])
        return _ProfileList(self._sdk.depth_profiles)

    def enable_frame_sync(self):
        pass

    def start(self, config):
        if (
            config.align_mode is self._sdk.OBAlignMode.HW_MODE
            and self._sdk.fail_hw_once
        ):
            self._sdk.fail_hw_once = False
            raise RuntimeError("hardware D2C unavailable")
        self.config = config

    def stop(self):
        self.stopped = True

    def wait_for_frames(self, timeout_ms):
        return self._sdk.frames

    def get_camera_param(self):
        return self._sdk.camera_param


class _FakeSdk:
    def __init__(
        self,
        color_profiles,
        depth_profiles,
        intrinsics=None,
        raw_depth_profile=None,
    ):
        self.color_profiles = color_profiles
        self.depth_profiles = depth_profiles
        self.raw_depth_profile = raw_depth_profile
        self.device_count = 1
        self.hw_supported = True
        self.fail_hw_once = False
        self.align_calls = 0
        self.transform_calls = 0
        self.transform_enabled = False
        self.has_depth_transform = True
        self.camera_param = _CameraParam(intrinsics or _Intrinsic())
        pixels = np.array(
            [
                [[255, 0, 0], [0, 255, 0]],
                [[0, 0, 255], [255, 255, 255]],
            ],
            dtype=np.uint8,
        )
        self.frames = _FrameSet(
            _ColorFrame(pixels, color_profiles[0]),
            _DepthFrame([[5000, 0], [10000, 20000]], depth_profiles[0]),
        )

        class Format:
            RGB = _EnumValue("RGB")
            Y16 = _EnumValue("Y16")

        class SensorType:
            COLOR_SENSOR = _EnumValue("COLOR_SENSOR")
            DEPTH_SENSOR = _EnumValue("DEPTH_SENSOR")

        class AlignMode:
            HW_MODE = _EnumValue("HW_MODE")
            SW_MODE = _EnumValue("SW_MODE")

        class StreamType:
            COLOR_STREAM = _EnumValue("COLOR_STREAM")

        class AggregateMode:
            FULL_FRAME_REQUIRE = _EnumValue("FULL_FRAME_REQUIRE")

        self.OBFormat = Format
        self.OBSensorType = SensorType
        self.OBAlignMode = AlignMode
        self.OBStreamType = StreamType
        self.OBFrameAggregateOutputMode = AggregateMode
        self.Context = lambda: _Context(self)
        self.Pipeline = lambda device: _Pipeline(self, device)
        self.Config = _Config
        self.AlignFilter = lambda align_to_stream: _AlignFilter(self, align_to_stream)


def _profiles():
    color = _Profile(640, 480, 30, _EnumValue("RGB"), _Intrinsic())
    depth = _Profile(640, 480, 30, _EnumValue("Y16"), _Intrinsic())
    return color, depth


class OrbbecSourceTests(unittest.TestCase):
    def test_mjpg_color_profile_is_decoded_to_bgr(self):
        image = np.full((8, 8, 3), [20, 40, 80], dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(ok)
        profile = _Profile(8, 8, 30, _EnumValue("MJPG"), _Intrinsic())
        decoded = _color_to_bgr(_ColorFrame(encoded.reshape(-1), profile))
        self.assertEqual(decoded.shape, (8, 8, 3))
        self.assertEqual(decoded.dtype, np.uint8)

    def test_hardware_d2c_frame_is_converted_to_project_frame(self):
        color, depth = _profiles()
        sdk = _FakeSdk([color], [depth])
        source = OrbbecSource(width=640, height=480, fps=30, sdk=sdk)
        try:
            self.assertEqual(source.actual_align_mode, "hw")
            frame = source.read()
            self.assertEqual(frame.color.shape, (2, 2, 3))
            self.assertEqual(frame.color[0, 0].tolist(), [0, 0, 255])
            self.assertEqual(frame.depth.tolist(), [[500, 0], [1000, 2000]])
            self.assertTrue(frame.has_depth)
            self.assertEqual(frame.K[0].tolist(), [100.0, 0.0, 1.0])
            self.assertEqual(frame.K[1].tolist(), [0.0, 110.0, 1.5])
        finally:
            source.close()

    def test_auto_mode_falls_back_to_software_alignment(self):
        color, depth = _profiles()
        sdk = _FakeSdk([color], [depth])
        sdk.fail_hw_once = True
        source = OrbbecSource(width=640, height=480, fps=30, sdk=sdk)
        try:
            self.assertEqual(source.actual_align_mode, "sw")
            self.assertGreaterEqual(sdk.align_calls, 1)
            self.assertTrue(source.read().has_depth)
        finally:
            source.close()

    def test_profile_selection_keeps_running_without_requested_resolution(self):
        color = _Profile(640, 480, 30, _EnumValue("RGB"), _Intrinsic())
        depth = _Profile(320, 240, 30, _EnumValue("Y16"), _Intrinsic())
        sdk = _FakeSdk([color], [depth])
        sdk.hw_supported = False
        source = OrbbecSource(width=1280, height=720, fps=30, sdk=sdk)
        try:
            self.assertEqual(source.actual_align_mode, "sw")
            self.assertEqual(source._color_profile.get_width(), 640)
            self.assertEqual(source._depth_profile.get_height(), 240)
        finally:
            source.close()

    def test_rle_depth_profile_is_decompressed_after_software_alignment(self):
        color = _Profile(640, 480, 30, _EnumValue("RGB"), _Intrinsic())
        raw_depth = _Profile(640, 480, 30, _EnumValue("Y16"), _Intrinsic())
        rle_depth = _Profile(640, 480, 30, _EnumValue("RLE"), _Intrinsic())
        sdk = _FakeSdk(
            [color],
            [rle_depth],
            raw_depth_profile=raw_depth,
        )
        sdk.hw_supported = False
        source = OrbbecSource(width=640, height=480, fps=30, sdk=sdk)
        try:
            frame = source.read()
            self.assertEqual(source.actual_align_mode, "sw")
            self.assertEqual(source._depth_profile.get_format().name, "RLE")
            self.assertEqual(frame.depth.tolist(), [[500, 0], [1000, 2000]])
            self.assertEqual(sdk.transform_calls, 1)
            self.assertTrue(sdk.transform_enabled)
        finally:
            source.close()

    def test_rle_without_recommended_transform_has_actionable_error(self):
        color = _Profile(640, 480, 30, _EnumValue("RGB"), _Intrinsic())
        rle_depth = _Profile(640, 480, 30, _EnumValue("RLE"), _Intrinsic())
        sdk = _FakeSdk([color], [rle_depth])
        sdk.hw_supported = False
        sdk.has_depth_transform = False
        with self.assertRaisesRegex(OrbbecSourceError, "DisparityTransform"):
            OrbbecSource(width=640, height=480, fps=30, sdk=sdk)

    def test_no_device_has_actionable_error(self):
        color, depth = _profiles()
        sdk = _FakeSdk([color], [depth])
        sdk.device_count = 0
        with self.assertRaisesRegex(OrbbecSourceError, "没有检测到 Orbbec"):
            OrbbecSource(width=640, height=480, fps=30, sdk=sdk)

    def test_main_build_source_forwards_orbbec_options(self):
        from main import build_source

        args = SimpleNamespace(
            source="orbbec",
            width=640,
            height=480,
            orbbec_fps=15,
            orbbec_align="sw",
            orbbec_serial="TEST-SN",
        )
        with patch("capture.orbbec_source.OrbbecSource") as source_class:
            result = build_source(args)
        source_class.assert_called_once_with(
            width=640,
            height=480,
            fps=15,
            align_mode="sw",
            device_serial="TEST-SN",
        )
        self.assertIs(result, source_class.return_value)


if __name__ == "__main__":
    unittest.main()
