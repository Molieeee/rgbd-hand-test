# 实体手显示

当前 scene 工作台默认使用手套式三维实体手，替代关键点球和细骨架。双击仓库根目录的 `start_workbench.cmd` 即可查看。

实体模型现使用 GitHub [WebXR Input Profiles 的 generic-hand](https://github.com/immersive-web/webxr-input-profiles/tree/main/packages/assets/profiles/generic-hand) 左右手资产，替换最初的圆柱/球拼接版本。资产包使用 [MIT 许可证](https://github.com/immersive-web/webxr-input-profiles/blob/main/packages/assets/LICENSE.md)，原许可证、固定 Git blob 标识和 SHA256 记录在 `assets/hand/` 中。运行时完全从本地读取，不再下载模型。

手掌、指根和指节使用原模型连续表面，默认哑光白手套，不使用绿色，也不显示指甲或肤色纹理。右手网格为 1360 顶点、2314 三角形；保留原有权重，通过 CPU 线性蒙皮将 25 个 WebXR 关节映射到 MediaPipe 21 点，额外掌骨由掌部变换估计。捏合时末端有轻微暖色提示。手部仍仅用于姿态显示，不增加碰撞、拾取或雕刻判定。

无相机 demo 模式使用资产本身的手部比例生成演示手，捏合姿态通过保持骨段长度的逆运动学生成，侧栏明确标注“演示手（非相机）”。“张掌预览”和“捏合预览”只改变演示姿态，不调用雕刻。选择 webcam/orbbec/replay 后，使用实际输入关键点及可用的左右手标签，不在检测失败时补入演示手。

“显示与模型信息”中可关闭“显示三维手”，或勾选“骨架调试模式”。原 cube 抓取演示默认仍使用骨架；Scene.set_hand_style("solid"/"skeleton") 可切换。Scene.update_hands() 的相机坐标输入接口保持不变，内部只执行一次 to_scene 转换。手消失或点坐标无效时隐藏几何体。

`render/hand_asset.py` 读取随项目固定的 GLB 数组、计算姿态变换及 CPU 蒙皮，`render/hand_mesh.py` 复用显示网格并设置白手套材质。左右手使用各自源资产，缺少左右标签时默认右手。该实现为关节位置重定向近似，极端扭转可能出现线性蒙皮褶皱；真实相机遮挡与追踪质量仍受感知模块影响。GLB 的资产坐标与相机/场景坐标通过绑定姿态变换对齐，不重复调用 to_scene。

验证命令：

```powershell
python -B -m unittest discover -s tests -v
python -B tests/verify_solid_hand.py D:/rgbd-solid-hand-qa
python -B tests/verify_workbench_backend.py
```

实体手测试覆盖源绑定姿态重建、演示骨长保持、姿态跟随、平移、白色与捏合颜色、左右手、异常点、丢失与重新出现、网格复用。实际 Open3D 场景另保存张掌、捏合、骨架调试、恢复实体模式及双手截图。真实摄像头手姿态未在本次实机验收。

远程 UI-patch-1 分支的根目录 workbench_ui.py 是另一个独立的 Canvas 原型，未在本次自动合入或覆盖；上述接入针对业务目录 rgbd_hand/rgbd_hand/ 的现有集成工作台。
