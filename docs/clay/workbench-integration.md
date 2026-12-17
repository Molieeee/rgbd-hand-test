# 泥坯工作台接入

`main.py` 与 `workbench_ui.py` 现已接入同一个统一场景后端。默认无需摄像头，启动后同时打开 Tk 工作台和独立 Open3D 窗口；同一场景包含可变拓扑灰陶泥坯、圆形转盘、浅木桌、细尖刻刀、宽刃刻刀和可抓取方块。当前使用 [陶艺工作室风格](studio-design.md)，常用雕刻操作集中于视图下方，笔刷、抓取和工具状态位于侧栏。

## 启动

在业务目录运行：

```powershell
cd D:\rgbd-hand-test\rgbd_hand\rgbd_hand
$pythonExe = '.venv/Scripts/python.exe'
& $pythonExe -B -X utf8 main.py
# 或：& $pythonExe -B -X utf8 workbench_ui.py
```

默认 `--scene clay --source demo`。`--source webcam`、`--source orbbec` 或 `--source replay --replay-dir 路径 --loop` 会打开相应输入源。输入源可在工作台侧栏切换，回放使用启动时指定的目录。失败时显示错误，仍可观察泥坯或切回 demo；不会悄悄把真实输入替换成模拟手。

`--no-ui` 仅打开独立 Open3D 场景；`--scene cube --source webcam` 保留原抓取演示。`workbench_ui.py --legacy-demo` 保留原 Canvas 立方体模拟，`--external` 保留原快照 UI 接口。

## 工作台操作

- 开始/暂停：控制输入处理与布尔切削。暂停时仍可转动观察、复位，并看到新画面。
- 双刻刀工具架：侧栏可悬停、拿取或放回细尖刻刀与宽刃刻刀；真实摄像头下，捏合点进入最近刻刀的抓取范围后即可拿起，两把刀使用同一套跟随和松手归位逻辑。
- 宽刃刻刀位于细刻刀下方 8 cm，刀刃外观宽约 24 mm。碰撞体为横放的平端圆柱，中心在刃根与刀尖的中点，轴线沿刀刃在水平面上的投影。刀刃竖直时，滚筒沿泥坯局部 X 轴放置。切断后只保留最大的主泥坯，分离的小块陶泥会自动移除。
- 方块抓取：侧栏“演示抓取”可在无相机时演示抓取和释放；真实手使用与旧抓取模式相同的吸附、移动、延迟释放、重力和桌面约束。
- “笔头半径”滑块实时调节细刻刀和宽刃滚筒的半径，范围为 0.2 至 1.0 cm。滚筒长度与半径等比变化，默认半径 0.50 cm 时长 4.90 cm。侧栏显示生效尺寸。方块抓取半径单独设置，点击“应用参数”生效。
- 左转/右转：改变泥坯位姿，保留局部变形；复位视角只改变观察相机。
- 重置场景：恢复初始形状及泥坯位姿。暂停时同样可执行。
- 鼠标拖动中央画面、滚轮：转动观察和缩放；独立三维窗口也可使用原生鼠标交互。
- 显示空间网格/手骨架：控制真实 Open3D 几何显示。

独立三维窗口快捷键为 `T` 拿取细尖刻刀、`H` 悬停细尖刻刀、`Y` 拿取宽刃刻刀、`U` 悬停宽刃刻刀、`G` 放回刻刀、`C` 方块演示、`R` 复位、`A/F` 转动、`V` 恢复视角、`Q/Esc` 退出。关闭工作台会停止并回收渲染进程；先关闭三维窗口时，后端释放资源，工作台保留最后画面并提示重新启动。

当前真实输入可以驱动实体手、相机预览、双刻刀悬停/拿取、方块抓取和局部雕刻。刀尖和刀刃根点通过场景位姿转换到泥坯局部坐标；细尖刻刀使用窄笔刷，宽刃刻刀以滚筒在前后两帧之间扫过的体积与当前泥坯求交并切削。平移时取两帧圆柱的凸包，转动时每段转角不超过 10°，各段扫掠体取并集。方块使用独立的位姿、重力与桌面约束。泥坯固定在转盘上，不应用方块物理。左右手稳定槽位、抓取防抖和换手候选逻辑均已接入统一场景。

## 模块与数据

`clay_runtime.py` 提供 `ClaySession`（运行状态、参数、当前网格）与 `run_clay()`（场景/输入源生命周期）。`main.py` 根据 scene/no-ui 选择后端或旧场景。`workbench_app.py` 创建 spawn 子进程，Tk 主线程以 50 ms 周期处理队列。

场景快照约 10 Hz，除既有网格、手势和输入状态外，还包含笔头半径 `brush_radius_m`、宽刃滚筒长度 `roller_length_m`、`tool_shelf`、`tool_hovered`、`tool_selected`、`object`、`grab_radius_m` 和 `object_pinch_distance_m`。`object` 提供方块抓取、临近、重力和相机位姿状态。队列只保留至多两帧，画面快照不会作为笔刷或抓取输入。输入 FPS 是输入处理速率，暂停时间包含在计时内，不作为渲染性能基准。

动作包括 `start/pause/reset/turn/view/orbit/zoom/configure/source/tool_hover/tool_select/tool_release/demo_cube/quit`。`tool_hover` 和 `tool_select` 使用 `knife` 或 `wide_knife` 指定工具。布尔切削通过 `BooleanClay` 的 `trimesh + manifold3d` 后端改变拓扑，`Scene.update_clay()` 检测 `topology_version` 后更新三角形数组并刷新颜色；方块通过原有 `Manipulator`、`FallingObject` 和 `Scene.update_object()` 更新。Tk 中使用 Pillow 按原图宽高比显示实际帧，没有把原生窗口嵌入 Tk。

## 验证

```powershell
& $pythonExe -B -X utf8 -m unittest discover -s tests -v
& $pythonExe -B -X utf8 tests/verify_workbench_backend.py
```

单元测试覆盖布尔切削、拓扑版本变化、暂停时拒绝修改、复位、参数、启动路由、双刻刀悬停/选取/放回、宽刃滚筒的等比缩放、扫掠与切槽深度、方块抓取与重力。集成脚本通过真实 Open3D 窗口、spawn 子进程和有界队列验证布尔削除、工具架、方块、暂停复位、观察动作和输入源错误恢复；相机输入使用合成 21 点与 BGR 图像夹具，不计作真实相机识别验收。

本机另在真实 Tk 窗口验证切削、暂停、暂停期间复位，确认状态与实际场景同步；以缺失回放目录启动工作台时，错误提示和圆柱桌面都正常显示。实际工作台 worker 另经过图像发送完成后正常退出的回归检查，避免提前终止队列 feeder 留下不完整帧。原 B01 采集脚本已显式使用 `--scene cube --no-ui`，避免默认入口变化后意外启动工作台。
