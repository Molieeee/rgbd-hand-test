# 手势抹平

## 识别规则

抹平手势模拟现实中的“四指并拢、拇指张开”动作。`GestureFSM` 使用米制 3D 关键点，并以手腕到中指 MCP 的距离归一化：

- 食指、中指、无名指和小指都充分伸直；
- 四指相邻指尖间距小于阈值，确保手掌形成连续接触面；
- 拇指尖与食指尖明显分开，避免与捏合手势冲突；
- 连续 3 帧满足后进入 `flattening`，连续 5 帧不满足后退出；
- 输出 `flatten_point` 作为四指掌垫接触中心，`flatten_normal` 作为掌心法线。

阈值位于 `interaction/gesture_fsm.py` 顶部。不同相机或手型需要重新标定时，应优先调整归一化阈值，而不是修改下游笔刷。

## 接触与笔刷

`FlattenController` 负责把场景坐标中的接触点转换到泥坯局部坐标：

1. 用 `ClayMesh.pose_scene` 的逆变换得到局部接触点和掌心法线；
2. 在固定拓扑上寻找最近顶点；
3. 接触距离超过容差，或掌心与表面明显不平行时，不落笔；
4. 使用最近顶点的外向法线和 `StrokeSampler` 维护连续笔画；
5. 调用 `interaction.sculpt.flatten()` 更新顶点，并只提交一次 `set_vertices()`。

`flatten()` 沿拾取法线计算笔刷邻域的相对高度，再把邻域拉向加权目标高度。与 `smooth()` 的逐点邻域平均相比，`flatten()` 更直接地回填凹坑和压低凸起。单步位移、整条笔画累计位移和边界权重限制与现有雕刻笔刷共用。

## 运行与验证

```powershell
python main.py --source webcam
python main.py --no-ui --source webcam
python -m unittest tests.test_flatten_gesture -v
```

无摄像头时可点击工作台“演示抹平”，或在独立三维窗口按 `S`。该演示走同一个 `FlattenController` 和 `flatten()` 笔刷，不是单独绘制的结果。
