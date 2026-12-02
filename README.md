# rgbd-hand-test

当前汇总版本把陶艺工作室场景、白色手套、刻刀工具架、可抓取方块、异常关键点保护及四指并拢抹平手势统一在同一个主工作台中。项目自带的本地 Python 3.10 环境位于仓库根目录的 `.venv/`。

Windows 下双击根目录的 `start_workbench.cmd`，会自动使用该环境打开工作台，不依赖默认 Python 或旧测试目录。也可在 PowerShell 中运行：

```powershell
cd "D:\大三\3D视觉课程\小组\rgbd-hand-test\rgbd_hand\rgbd_hand"
..\..\.venv\Scripts\python.exe -B -X utf8 main.py
```

默认无需摄像头，同时显示工作台与 Open3D 统一场景，可演示凹坑、抹平、刻刀悬停/选取和方块抓取。真实输入模式用 `start_workbench.cmd --source webcam`；`--scene cube` 仅用于保留旧版独立抓取入口。

`assets/hand/` 中的左右手模型、MIT 许可证和来源记录均已保留，运行无需联网。自动化测试位于业务目录的 `tests/`，它们属于源码，不作为临时输出删除。历史基线记录也保留在 `docs/`。

环境安装见 [运行说明](rgbd_hand/rgbd_hand/README.md)，界面操作见 [泥坯工作台接入](rgbd_hand/rgbd_hand/docs/clay/workbench-integration.md)。

