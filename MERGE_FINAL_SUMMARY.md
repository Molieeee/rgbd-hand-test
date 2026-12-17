# RGB-D 手势陶泥雕刻工作台合并说明

2026 年 12 月 17 日 · [打开 merge_final 完整代码](https://github.com/Molieeee/rgbd-hand-test/tree/merge_final)

本次将 `NK2` 的双刻刀布尔切削与 `codex/scene-D-iza2-merge` 的陶艺工作室场景合并到 **`merge_final`**。默认桌面已移除可拾取的小方块。运行新版请切换到 `merge_final`，直接在仓库根目录启动 `main.py`。`main` 仅新增本说明，原有代码和早期整合说明保持不变。

![合并后的工作室实景预览](https://raw.githubusercontent.com/Molieeee/rgbd-hand-test/merge_final/docs/clay/merged-scene-preview.png)

## 1. 运行与操作

建议使用 Python 3.10 和独立虚拟环境。在已有仓库中先保存本地修改，再执行以下命令。

```bash
git fetch origin
git switch merge_final
python -m pip install -r requirements.txt
python main.py
```

| 使用场景 | 启动命令 |
| --- | --- |
| 无相机预览双手、工作台和工具架 | `python main.py` |
| 普通摄像头雕刻 | `python main.py --source webcam` |
| Orbbec 深度相机雕刻 | `python main.py --source orbbec` |
| 只打开 Open3D 窗口 | `python main.py --no-ui` |
| 单独运行原立方体抓取演示 | `python main.py --scene cube --source webcam` |

Orbbec 模式还需安装设备对应的 SDK 和 Python 绑定。项目使用过的绑定版本为 `pyorbbecsdk2==2.1.2`。可先运行 `python -m capture.orbbec_source --list` 检查设备识别情况。

- **无相机预览**　使用侧栏查看张掌、捏合、刻刀悬停和选取状态。演示手不会自动拿刀或改变泥坯。
- **真实手雕刻**　右手靠近刀柄并捏合拇指与食指，持刀贴近泥坯移动，松开后刻刀归位。左手握拳可转动泥坯。
- **尺寸调节**　笔头半径控制细刻刀半径，同时等比缩放宽刃滚筒的半径和长度。默认半径 5 mm、长度 49 mm。刻刀抓取半径单独控制拿刀距离。
- **窗口快捷键**　`T/H` 选取或悬停细刻刀，`Y/U` 选取或悬停宽刃刀，`G` 放回，`A/F` 旋转，`R` 复位，`V` 恢复视角，`Q/Esc` 退出。

## 2. 合并内容

| 来源 | 保留与调整 |
| --- | --- |
| `NK2` · `a70be5a` | 保留细刻刀轨迹切削、横置滚筒切削、笔头尺寸联动、动态网格更新，以及 manifold3d 3.5.5 和 4.0.0 的圆柱参数兼容处理。 |
| `codex/scene-D-iza2-merge` · `e51f76a` | 引入木制工作台、红格桌布、白瓷托盘、转盘、双手预览及新版侧栏，保留双刀同纵深、上下相距 8 cm 的布局。 |
| `merge_final` | 移除陶泥场景的方块网格、抓取和重力逻辑、演示按钮、状态提示及 `C` 快捷键。保留独立立方体演示。 |

## 3. 两个技术难点

### 连续碰撞检测与扫掠体构建

逐帧只减去刀具当前位置的实体，快速挥刀时可能在两帧之间留下断点。宽刃刀采用以刃口中点为中心的横置圆柱。平移时取相邻两帧圆柱的凸包，转向时按每段不超过 10° 插值，再合并各段扫掠体。刃根或刀尖单帧跳变超过 12 cm 时重新起刀，避免跟踪异常造成长距离误切。

### 布尔切削与动态拓扑更新

切削会改变网格顶点数量和三角形连接关系。后端使用 manifold3d 对当前泥坯和扫掠体执行布尔差运算，切断后保留体积最大的连通块。渲染端根据拓扑版本号更新三角形索引，并在形状变化时刷新顶点与法线。当前版本会移除切下的小块，无法将其作为独立对象继续雕刻。

## 4. 验证结果与边界

```bash
python -m unittest discover -s tests -v
python tests/verify_workbench_backend.py
```

- 两套本地环境各通过 55 项单元测试，覆盖滚筒尺寸、连续扫掠、实际槽深、工具架布局及陶泥场景禁用方块等行为。
- Open3D 集成测试通过，覆盖切削、暂停复位、输入切换、预览和退出。另用实际渲染画面确认方块已移除，双手捏合预览不会误切。
- Tk 侧栏已检查刻刀悬停、拿取、放回和笔头滑块联动。本次集成测试使用合成手部输入，尚未进行真实深度摄像头下的连续雕刻验收。

更多细节见 [工作台接入说明](https://github.com/Molieeee/rgbd-hand-test/blob/merge_final/docs/clay/workbench-integration.md) 和 [场景设计说明](https://github.com/Molieeee/rgbd-hand-test/blob/merge_final/docs/clay/studio-design.md)。
