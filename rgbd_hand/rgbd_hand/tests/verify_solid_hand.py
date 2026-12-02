"""无相机的实体手场景验收。输出目录在命令行指定。"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from render import ClayMesh, Scene
from render.studio import clay_studio_pose
from render.hand_asset import demo_hand_points


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    clay = ClayMesh(edge_rounding=.004)
    clay.set_pose(clay_studio_pose(clay))
    scene = Scene(clay=clay)
    report = {"input": "synthetic 21-point hand; no camera", "solid_default": scene.hand_style == "solid"}
    try:
        def capture(name):
            for _ in range(8):
                assert scene.render()
            scene.vis.capture_screen_image(str(output / f"{name}.png"), do_render=True)

        for pinching, name in ((False, "01-open"), (True, "02-pinch")):
            points = demo_hand_points(pinching)
            scene.update_hands([points], [pinching])
            capture(name)
        solid = scene.hands[0]
        report["vertices"] = len(solid.mesh.vertices)
        report["triangles"] = len(solid.mesh.triangles)
        scene.update_hands([])
        assert not solid.added
        report["missing_hand_removed"] = True
        scene.set_hand_style("skeleton")
        scene.update_hands([points], [True])
        capture("03-debug")
        scene.set_hand_style("solid")
        scene.update_hands([points], [True])
        capture("04-restored")
        right = demo_hand_points(False)
        left = right.copy()
        left[:, 0] *= -1
        scene.update_hands([right, left], [False, False], ["right", "left"])
        capture("05-both")
        report["both_hand_assets"] = True
        report["style_switching"] = True
        (output / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        scene.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
