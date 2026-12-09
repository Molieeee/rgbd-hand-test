"""桌面工具架原型：细尖刻刀与宽刃刻刀的放置、悬停高亮和选取。

    python tool_demo.py
    python tool_demo.py --verify-dir D:/tmp/tool_verify

这是本地原型，不接摄像头、不修改 main.py。E 接入手部后，把捏合点转到
场景坐标，调用 ToolRack.pick() / set_pointer() / select() 即可复用。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import open3d as o3d

from render import ClayMesh, Scene
from render.tool_rack import ToolRack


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
    hover = rack.set_pointer(knife_point)
    report["hover_knife"] = hover
    _capture(scene, output, "02-hover-knife")

    report["selected_knife"] = rack.select("knife")
    _capture(scene, output, "03-knife-selected")

    wide_point = positions["wide_knife"]
    report["hover_wide_knife"] = rack.set_pointer(wide_point)
    report["selected_wide_knife"] = rack.select("wide_knife")
    _capture(scene, output, "04-wide-knife-selected")

    rack.set_pointer(None)
    rack.release()
    report["released"] = rack.selected is None
    _capture(scene, output, "05-released")
    (output / "tools.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Clay tool rack prototype")
    parser.add_argument("--view", choices=["first", "camera"], default="first")
    parser.add_argument("--verify-dir", type=Path)
    args = parser.parse_args()

    clay = ClayMesh()
    pose = np.eye(4)
    pose[:3, 3] = [0.0, -0.18 + clay.height / 2.0, -0.50]
    clay.set_pose(pose)
    scene = Scene(
        window_name="Tool rack | 1 narrow  2 wide  0 release  Q quit",
        clay=clay,
        focus_distance=0.50,
        look_at_y=0.15,
        first_person=args.view == "first",
    )
    rack = ToolRack(
        scene.vis,
        table_top=0.18,
        table_center_z=0.55,
        mat_offset_z=0.08,
    )
    rack.add()

    try:
        if args.verify_dir:
            verify(scene, rack, args.verify_dir)
            return

        print(
            "1 narrow | 2 wide | 0 release | H/J hover | K clear hover | R reset | "
            "A/F turn clay | V view | Q quit"
        )

        positions = rack.tool_positions()

        def pick_callback(name: str):
            def callback(vis) -> bool:
                rack.select(name)
                print(f"selected: {rack.selected}")
                return False
            return callback

        def release_callback(vis) -> bool:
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
            scene.reset_clay()
            rack.reset()
            print("reset")
            return False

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
        scene.vis.register_key_callback(ord("2"), pick_callback("wide_knife"))
        scene.vis.register_key_callback(ord("0"), release_callback)
        scene.vis.register_key_callback(ord("H"), hover_callback("knife"))
        scene.vis.register_key_callback(ord("J"), hover_callback("wide_knife"))
        scene.vis.register_key_callback(ord("K"), clear_hover_callback)
        scene.vis.register_key_callback(ord("R"), reset_callback)
        scene.vis.register_key_callback(ord("A"), turn_callback(-0.15))
        scene.vis.register_key_callback(ord("F"), turn_callback(0.15))
        scene.vis.register_key_callback(ord("V"), view_callback)
        scene.vis.register_key_callback(ord("Q"), quit_callback)
        while scene.render():
            time.sleep(0.01)
    finally:
        scene.close()


if __name__ == "__main__":
    main()
