# RGB-D 手部交互项目整合说明

## 1. 文档信息

| 项目 | 内容 |
| --- | --- |
| 整理日期 | 2026-12-02 |
|  |
| 完整整合分支 | `merge` |
| 独立抹平分功能分支 | `flatten-gesture` |
| 默认运行入口 | `start_workbench.cmd, main.py` |
| 核心业务目录 | `rgbd_hand/rgbd_hand` |
| 推荐 Python 版本 | Python 3.10 |

本文档用于记录 `merge` 分支已经整合的功能、运行方法、操作方式和后续接口修改位置。
如果代码接口发生变化，应同步更新本文档和相关测试。

## 2. 整合结果

`merge` 将原先分散在多个功能分支中的能力汇总到同一个工作台和同一套场景运行时中。

| 功能部分 | 已整合内容 | 主要实现位置 |
| --- | --- | --- |
| 陶艺泥坯场景 | 灰陶圆柱泥坯、转盘、桌面、工作室光照和场景视角 | `render/` |
| 泥坯形状编辑 | 固定演示凹坑、网格拓扑更新、复位和版本管理 | `clay_runtime.py`、`render/clay_mesh.py` |
| 四指抹平手势 | 四指伸直并拢、拇指外张，手掌贴近泥坯后持续整平 | `interaction/gesture_fsm.py`、`interaction/flatten_controller.py` |
| 抹平演示 | 无摄像头时使用同一抹平控制器生成并压平低起伏 | `ClaySession.demo_flatten()` |
| 白色实体手 | 左右手 GLB 模型、手势高亮、骨架调试模式和手部显示切换 | `render/hand_mesh.py`、`assets/hand/` |
| 刻刀工具架 | 刻刀显示、指针悬停、选取和放回；真实手可通过捏合选取 | `render/tool_rack.py`、`render/scene.py` |
| 方块交互 | 方块显示、捏合抓取、跟随移动、延迟释放和状态提示 | `interaction/manipulator.py`、`clay_runtime.py` |
| 方块物理 | 释放后的重力、桌面碰撞、边界范围和高度约束 | `interaction/physics.py` |
| 多种输入源 | `demo`、`webcam`、`orbbec`、`replay` 统一接入 | `capture/`、`perception/`、`main.py` |
| 双手槽位稳定 | 根据左右手标签稳定分配控制槽，降低检测顺序变化带来的抖动 | `perception/handedness.py` |
| 工作台界面 | Tkinter 工作台、按钮、参数、相机预览、状态显示和 Open3D 画面 | `workbench_ui.py`、`workbench_app.py` |
| 进程与队列 | Tk 主进程和 Open3D 后端进程分离，通过有界队列交换动作和快照 | `workbench_app.py` |
| 自动化验证 | 网格、手势、抹平、工具架、方块、场景接入和资源回收测试 | `tests/` |

### 2.1 抹平功能分支

`flatten-gesture` 保存独立的四指抹平分功能版本。它主要用于：

- 单独查看抹平手势的实现和测试；
- 对照整合前后的差异；
- 后续继续迭代抹平算法，而不直接改动完整工作台。

完整工作台版本仍在 `merge` 中维护。抹平分功能合并进入完整版本后，应优先在 `merge`
或新的功能分支上继续修改，不建议直接改动历史功能分支。

### 2.2 当前功能边界

- 刻刀工具架已经支持悬停、选取和放回，但“选取刻刀后自动雕刻泥坯”尚未接入。
- 当前实际改变泥坯形状的入口是“演示凹坑”“演示抹平”和真实四指抹平手势。
- 方块具有独立的重力与桌面碰撞，不会改变泥坯网格。
- `orbbec` 已保留统一输入接口，但没有真实 Orbbec 设备时仍需硬件联调。
- 抹平识别依赖 MediaPipe 关键点质量、光照和手掌朝向，换设备后可能需要重新标定阈值。

## 3. 运行环境

### 3.1 依赖版本

项目依赖记录在：

```text
rgbd_hand/rgbd_hand/requirements.txt
```

主要版本为：

```text
Python 3.10
mediapipe 0.10.21
numpy 1.26.4
opencv-python 4.11.0.86
open3d 0.18.0
Pillow >=10,<13
```

推荐使用仓库根目录的本地虚拟环境：

```text
.venv/
```

### 3.2 首次安装

在仓库根目录执行：

```powershell
cd "D:\大三\3D视觉课程\小组\rgbd-hand-test"

py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r ".\rgbd_hand\rgbd_hand\requirements.txt"
```

如果使用 Conda，也可以创建 Python 3.10 环境后安装同一份 `requirements.txt`。
`pyorbbecsdk` 不应直接从 PyPI 安装，具体说明见 `requirements.txt` 注释。

### 3.3 OpenGL 检查

Open3D 需要可用的 OpenGL 图形环境。若出现：

```text
GLFW Error: WGL: The driver does not appear to support OpenGL
```

应优先检查显卡驱动、远程桌面设置和系统图形加速。可以在项目虚拟环境中执行：

```powershell
.\.venv\Scripts\python.exe -c "import open3d as o3d; v=o3d.visualization.Visualizer(); print(v.create_window('Open3D test', 320, 240)); v.destroy_window()"
```

正常输出应包含：

```text
create_window = True
```

## 4. 打开项目

### 4.1 默认演示模式

默认模式不访问摄像头，同时打开 Tk 工作台和独立 Open3D 场景：

```powershell
cd "D:\大三\3D视觉课程\小组\rgbd-hand-test"
.\start_workbench.cmd
```

### 4.2 使用普通摄像头

```powershell
.\start_workbench.cmd --source webcam
```

指定摄像头编号：

```powershell
.\start_workbench.cmd --source webcam --camera 1
```

### 4.3 回放录制数据

```powershell
.\start_workbench.cmd --source replay --replay-dir ".\path\to\replay" --loop
```

### 4.4 只打开 Open3D 场景

```powershell
.\start_workbench.cmd --no-ui
```

### 4.5 使用 Orbbec

```powershell
.\start_workbench.cmd --source orbbec --width 640 --height 480
```

### 4.6 旧版独立方块抓取场景

```powershell
.\start_workbench.cmd --scene cube --source webcam
```

### 4.7 直接使用 Python

```powershell
cd "D:\大三\3D视觉课程\小组\rgbd-hand-test\rgbd_hand\rgbd_hand"
..\..\.venv\Scripts\python.exe -B -X utf8 main.py
```

## 5. 使用方式

### 5.1 无摄像头演示

启动默认工作台后，可以直接使用侧栏和底部按钮：

- “演示凹坑”：在固定位置生成真实网格凹坑。
- “演示抹平”：先生成低起伏，再使用同一 `FlattenController` 压平。
- “拿取刻刀 / 放回刻刀”：演示工具架选择状态。
- “演示抓取”：演示方块抓取和释放后的重力效果。
- “左转 / 右转”：旋转泥坯，同时保留局部网格变形。
- “复位视角”：只恢复观察相机。
- “重置场景”：恢复泥坯、方块和工具初始状态。

### 5.2 真实抹平手势

1. 启动 `--source webcam`，让整只手进入摄像头画面。
2. 食指、中指、无名指和小指伸直并保持并拢。
3. 拇指明显张开，不要与食指形成捏合。
4. 手掌或四指掌垫朝向泥坯表面，并靠近表面。
5. 保持手势并缓慢移动，接触点会映射到最近泥坯表面。
6. 连续 3 帧满足条件后进入抹平状态，连续 5 帧不满足后退出。

如果手势已经识别但笔刷没有作用，优先检查：

- 掌心是否与泥坯表面大致平行；
- 接触点是否进入距离容差；
- 手部关键点是否稳定；
- 是否误触发了捏合手势。

### 5.3 真实工具与方块交互

- 捏合点进入刻刀范围并完成捏合，可以选取刻刀。
- 移动手部可以移动已抓取的方块。
- 松开捏合后，方块根据当前物理状态移动或下落。
- 手部短暂丢失时，抓取逻辑会保留短时间，避免检测抖动导致物体突然掉落。

### 5.4 独立 Open3D 窗口快捷键

| 按键 | 功能 |
| --- | --- |
| `D` | 放置演示凹坑 |
| `S` | 演示抹平 |
| `T` | 选取刻刀 |
| `H` | 悬停刻刀 |
| `G` | 放回刻刀 |
| `C` | 方块抓取/释放演示 |
| `R` | 重置场景 |
| `A` / `F` | 向左/向右转动泥坯 |
| `V` | 恢复观察视角 |
| `Q` / `Esc` | 退出 |

## 6. 数据流与进程结构

统一数据流如下：

```text
Frame
  -> MediaPipe 21 点
  -> WebcamHand3D / DepthHand3D
  -> EMA 平滑
  -> GestureFSM
  -> 抹平 / 抓取 / 工具选择
  -> ClayMesh / Manipulator / FallingObject / ToolRack
  -> Open3D Scene
  -> snapshot
  -> Tk 工作台
```

Tk 工作台与 Open3D 渲染在不同进程中运行：

```text
workbench_ui.py
      |
      | actions Queue
      v
workbench_app.py -> clay_runtime.run_clay()
      ^
      | snapshots Queue，最多保留两帧
      |
workbench_ui.py
```

动作队列负责操作请求，快照队列负责状态和画面显示。渲染画面不会被当作手部输入或笔刷输入。

## 7. 修改接口的位置

| 修改目标 | 文件与接口 | 说明 |
| --- | --- | --- |
| 命令行参数 | `main.py: parse_args()` | 新增或修改启动参数 |
| 输入源创建 | `main.py: build_source()` | 将参数映射到具体相机或回放实现 |
| 工作台启动 | `main.py: main()`、`workbench_app.py: launch()` | 路由 Tk、独立窗口和旧方块场景 |
| 后端进程 | `workbench_app.py: backend()` | Open3D 后端生命周期和快照发布 |
| 动作入口 | `clay_runtime.py: ClaySession.action()` | 新增 UI 或外部控制动作 |
| 场景主循环 | `clay_runtime.py: run_clay()` | 输入、手势、渲染、快照发布 |
| 快照字段 | `clay_runtime.py: ClaySession.snapshot()` | 增加 UI 所需状态时必须处理默认值 |
| Tk 界面 | `workbench_ui.py: HandWorkbench` | 控件、布局、按钮和状态显示 |
| 控件动作 | `workbench_ui.py: _action()` | UI 动作进入后端队列 |
| 相机接口 | `capture/base.py: Frame`、`CameraSource` | 所有相机实现必须遵守的帧格式 |
| 新相机 | `capture/`、`main.build_source()` | 增加新的 `CameraSource` 实现 |
| 手部 3D 来源 | `perception/hand3d.py` | `WebcamHand3D` 和 `DepthHand3D` |
| MediaPipe 封装 | `perception/hand_landmarker.py` | 模型创建与关键点检测 |
| 左右手槽位 | `perception/handedness.py` | 标签解析和双手槽位分配 |
| 手势阈值 | `interaction/gesture_fsm.py` | 捏合、张掌、握拳和抹平判定 |
| 抹平接触 | `interaction/flatten_controller.py` | 场景坐标到泥坯局部坐标、接触容差和笔画 |
| 雕刻算法 | `interaction/sculpt.py` | 笔刷邻域、单步限制、整平和平滑算法 |
| 方块跟随 | `interaction/manipulator.py` | 抓取、相对位姿、释放延迟 |
| 方块物理 | `interaction/physics.py` | 重力、桌面高度和边界碰撞 |
| 泥坯网格 | `render/clay_mesh.py` | 固定拓扑、顶点、姿态、版本和快照 |
| 场景几何 | `render/scene.py` | 泥坯、手、方块、工具架和相机 |
| 手部显示 | `render/hand_mesh.py` | 实体手、骨架和手势高亮 |
| 工具架 | `render/tool_rack.py` | 工具网格、位置、悬停和选择 |
| 场景坐标转换 | `render/scene.py: to_scene()` | 相机坐标系与 Open3D 场景坐标系转换 |
| 测试 | `tests/` | 修接口时同步更新对应测试 |

## 8. 扩展接口的操作步骤

### 8.1 新增一个工作台动作

1. 在 `workbench_ui.py` 中发送新的 `action["type"]`。
2. 在 `ClaySession.action()` 中处理该动作。
3. 如果动作会影响场景，在 `clay_runtime.py: apply()` 或主循环中同步几何。
4. 在 `ClaySession.snapshot()` 中增加必要状态。
5. 在 `workbench_ui.py` 中读取快照并刷新控件。
6. 在 `tests/test_clay_session.py` 或相应测试中覆盖暂停、复位和状态更新。

### 8.2 新增输入源

1. 在 `capture/` 中新增 `CameraSource` 实现。
2. 保证 `read()` 返回 `Frame`，颜色为 BGR `uint8`，时间戳单调递增。
3. 有深度时提供 `depth` 和 `K`，并确认深度已对齐到彩色图。
4. 在 `main.build_source()` 中注册名称。
5. 在 `main.parse_args()` 的 `--source` 选项中加入名称。
6. 在 `clay_runtime.py: open_input()` 中确认输入源支持同一处理链路。
7. 增加失败恢复、资源关闭和回放测试。

### 8.3 调整抹平手势

- 只调整手势识别：修改 `interaction/gesture_fsm.py` 顶部常量。
- 调整接触范围：修改 `FlattenController.set_contact_tolerance()` 或初始值。
- 调整笔刷宽度：通过 `FlattenController.set_radius()` 或工作台参数传入。
- 调整抹平强度：通过 `FlattenController.set_strength()` 或工作台参数传入。
- 调整实际几何算法：修改 `interaction/sculpt.py: flatten()`。

修改后至少运行：

```powershell
python -m unittest tests.test_flatten_gesture -v
```

### 8.4 新增工具

1. 在 `render/tool_rack.py` 中增加工具网格、位置和名称。
2. 在 `clay_runtime.py` 的 `TOOL_LABELS` 中增加名称和界面标签。
3. 确认 `Scene.select_tool()` 和 `ToolRack.select()` 能处理新工具。
4. 在 `ClaySession.action()` 中增加对应的选择状态。
5. 在 `workbench_ui.py` 和快照中加入工具显示。
6. 如果新工具需要雕刻，应单独实现工具接触点和笔刷命令，不要直接复用选择状态。

### 8.5 调整方块物理

- 抓取半径和吸附：`interaction/manipulator.py`
- 重力、桌面碰撞和反弹：`interaction/physics.py`
- 双手候选、抓取槽位和状态同步：`clay_runtime.py: ClaySession.update_cube()`
- 方块变换和颜色状态：`render/scene.py: update_object()`

修改后检查 `tests/test_clay_session.py` 和 `tests/test_hand_optimization.py`。

## 9. 验证方法

在核心目录运行：

```powershell
cd "D:\大三\3D视觉课程\小组\rgbd-hand-test\rgbd_hand\rgbd_hand"

& ..\..\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v
& ..\..\.venv\Scripts\python.exe -B -X utf8 tests\verify_workbench_backend.py
```

当前整理版本在 2026-12-02 的验证结果：

- `48` 个单元测试全部通过；
- 真实 Open3D 窗口可以创建；
- 工作台后端、输入源恢复、合成手势、工具架、方块和资源关闭集成脚本通过；
- `pip check` 无依赖冲突。

日常修改至少应确认：

1. 默认 `demo` 能打开并显示泥坯、工具架和方块；
2. `--source webcam` 能显示相机预览和三维手；
3. 凹坑、演示抹平和重置可以正常执行；
4. 关闭 Tk 或 Open3D 窗口后进程能够退出；
5. 新增接口有对应单元测试或集成测试。

## 10. 协作建议

- 新功能先建立独立功能分支，再通过 Pull Request 合并到 `main`。
- 不要在多人共享的功能分支上直接强制覆盖历史。
- 修改动作、快照字段、坐标单位或文件格式时，同时更新本文档和测试。
- 提交前确认 Git 作者身份与本机 GitHub 邮箱一致。
- 上传前检查 `.venv/`、缓存、录制数据和临时图片没有被误提交。
