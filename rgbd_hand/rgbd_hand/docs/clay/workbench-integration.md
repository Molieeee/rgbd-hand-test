# 泥坯工作台接入

`main.py` 与 `workbench_ui.py` 现已接入同一个统一场景后端。默认无需摄像头，启动后同时打开 Tk 工作台和独立 Open3D 窗口；同一场景包含灰陶泥坯、圆形转盘、浅木桌、刻刀工具架和可抓取方块。当前使用 [陶艺工作室风格](studio-design.md)，常用雕刻操作集中于视图下方，笔刷、抓取和工具状态位于侧栏。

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

- 开始/暂停：控制输入处理与演示凹坑操作。暂停时仍可转动观察、复位，并看到新画面。
- 放置演示凹坑：在泥坯局部固定位置生成真实几何变形；重复点击从初始形状计算，不累加。
- 手势抹平：四指伸直并拢、拇指明显外张，手掌贴近泥坯并缓慢抹动。手势连续 3 帧稳定后进入抹平状态，接触点会映射到最近泥坯表面。
- 演示抹平：无需摄像头，使用同一整平控制器生成低起伏并压平，便于回归和展示。
- 刻刀工具架：侧栏可悬停、拿取或放回刻刀；真实摄像头下，捏合点进入工具范围并捏合也会选取刻刀。
- 方块抓取：侧栏“演示抓取”可在无相机时演示抓取和释放；真实手使用与旧抓取模式相同的吸附、移动、延迟释放、重力和桌面约束。
- 演示半径/深度：分别使用 cm 显示，后端使用米。点击“应用演示参数”后再放置凹坑；“详细数据”显示实际生效值。
- 左转/右转：改变泥坯位姿，保留局部变形；复位视角只改变观察相机。
- 重置场景：恢复初始形状及泥坯位姿。暂停时同样可执行。
- 鼠标拖动中央画面、滚轮：转动观察和缩放；独立三维窗口也可使用原生鼠标交互。
- 显示空间网格/手骨架：控制真实 Open3D 几何显示。

独立三维窗口快捷键为 `D` 凹坑、`S` 演示抹平、`T` 拿取刻刀、`H` 悬停刻刀、`G` 放回刻刀、`C` 方块演示、`R` 复位、`A/F` 转动、`V` 恢复视角、`Q/Esc` 退出。关闭工作台会停止并回收渲染进程；先关闭三维窗口时，后端释放资源，工作台保留最后画面并提示重新启动。

当前真实输入可以驱动实体手、相机预览、刻刀悬停/选取、方块抓取和抹平笔刷。抹平接触点通过场景位姿转换到泥坯局部坐标，再选取最近表面顶点及其法线；方块使用独立的位姿、重力与桌面约束。泥坯固定在转盘上，不应用方块物理。左右手稳定槽位、抓取防抖和换手候选逻辑均已接入统一场景。

## 模块与数据

`clay_runtime.py` 提供 `ClaySession`（运行状态、参数、当前网格）与 `run_clay()`（场景/输入源生命周期）。`main.py` 根据 scene/no-ui 选择后端或旧场景。`workbench_app.py` 创建 spawn 子进程，Tk 主线程以 50 ms 周期处理队列。

场景快照约 10 Hz，除既有网格、手势和输入状态外，还包含 `tool_shelf`、`tool_hovered`、`tool_selected`、`object`、`grab_radius_m` 和 `object_pinch_distance_m`。`object` 提供方块抓取、临近、重力和相机位姿状态。队列只保留至多两帧，画面快照不会作为笔刷或抓取输入。输入 FPS 是输入处理速率，暂停时间包含在计时内，不作为渲染性能基准。

动作包括 `start/pause/reset/dent/demo_flatten/turn/view/orbit/zoom/configure/source/tool_hover/tool_select/tool_release/demo_cube/quit`。顶点/位姿/法线更新仍通过 `ClayMesh` 和 `Scene.update_clay()`；方块通过原有 `Manipulator`、`FallingObject` 和 `Scene.update_object()` 更新。Tk 中使用 Pillow 按原图宽高比显示实际帧，没有把原生窗口嵌入 Tk。

## 验证

```powershell
& $pythonExe -B -X utf8 -m unittest discover -s tests -v
& $pythonExe -B -X utf8 tests/verify_workbench_backend.py
```

单元测试覆盖原网格拓扑、暂停时拒绝修改、复位、参数、启动路由、工具架悬停/选取/放回、方块抓取与重力，以及四指并拢/拇指外张手势迟滞和局部整平。集成脚本通过真实 Open3D 窗口、spawn 子进程和有界队列验证凹坑、抹平、工具架、方块、暂停复位、观察动作和输入源错误恢复；相机输入使用合成 21 点与 BGR 图像夹具，不计作真实相机识别验收。

本机另在真实 Tk 窗口点击凹坑、暂停、暂停期间复位，确认状态与实际场景同步；以缺失回放目录启动工作台时，错误提示和圆柱桌面都正常显示。实际工作台 worker 另经过图像发送完成后正常退出的回归检查，避免提前终止队列 feeder 留下不完整帧。原 B01 采集脚本已显式使用 `--scene cube --no-ui`，避免默认入口变化后意外启动工作台。
