# WebXR 手部资产

来源：immersive-web/webxr-input-profiles 的 `packages/assets/profiles/generic-hand/left.glb` 和 `right.glb`。

- 仓库：https://github.com/immersive-web/webxr-input-profiles
- 资产包授权：https://github.com/immersive-web/webxr-input-profiles/blob/main/packages/assets/LICENSE.md
- 本目录保留原 MIT 许可证 `LICENSE.txt`。
- `source.json` 记录下载的 Git blob SHA 与文件 SHA256，避免依赖移动分支的版本。

两个 GLB 原文件未修改。运行时去掉纹理呈现、使用白手套顶点颜色，并按 21 点输入在 CPU 上重新计算关节变换和线性蒙皮。重定向和显示代码位于 `render/hand_asset.py`、`render/hand_mesh.py`；不是复制上游 JavaScript 运行时。

模型在运行时无需联网。不要删除许可证；随项目分发时一并保留本目录的来源与授权。
