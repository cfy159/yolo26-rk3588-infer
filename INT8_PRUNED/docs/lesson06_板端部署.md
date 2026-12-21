# 第 6 课：板端部署

**这节课讲什么**：怎么把量化好的模型跑在 RK3588 板子上？部署脚本怎么用？
怎么读板端耗时数据？遇到问题怎么快速定位？对应 `../scripts/5_deploy/`。

---

## 1. 板端环境：只需要 rknnlite

板端（RK3588，aarch64 Linux）只需要一个 AI 依赖：

```bash
pip install rknn_toolkit_lite2-<version>-cp<py>-linux_aarch64.whl
```

- wheel 版本必须与板子 **NPU 驱动**匹配（版本不匹配会加载失败）；
  下载：https://github.com/airockchip/rknn-toolkit2/tree/master/rknn-toolkit-lite2/packages
- Python 版本要和 wheel 的 cp<py> 对应；
- **板端只有 rknnlite**（`from rknnlite.api import RKNNLite`），没有完整的
  rknn-toolkit2——转换/量化都在 PC 上做完，板端只负责"加载 .rknn 跑推理"。

加上常规依赖（numpy/opencv），部署脚本就齐了。

## 2. 部署脚本：deploy_int8.py 三种模式

`../scripts/5_deploy/deploy_int8.py` 是自包含脚本（只依赖 numpy/cv2/rknnlite），
按你给的东西自动选模式：

```bash
# 模式 1: 单图（给一个图片文件）
python deploy_int8.py photo.jpg
#   -> 同目录生成 photo_result.jpg（画好框的图）+ 终端打印检测框/耗时

# 模式 2: 批量（给一个目录）
python deploy_int8.py images_dir/
#   -> images_dir/results_int8/ 下生成所有结果图 + detections.json 汇总

# 模式 3: 摄像头/视频/RTSP（给设备索引或流地址）
python deploy_int8.py 0                          # 摄像头 0, 实时窗口 + FPS 叠加
python deploy_int8.py rtsp://user:pass@ip/stream # RTSP 流
python deploy_int8.py video.mp4 --save-video out.mp4
```

常用参数：`--conf 0.2`（置信度阈值）、`--core-mask 0_1_2`（NPU 核，默认三核）、
`--json det.json`（结果存 JSON）、`--model <路径>`（指定模型）、
`--agnostic-nms`（跨类别 NMS）。

**INT8 模型的三输出拆分**（第 4 课的手术产物）脚本会自动拼装处理，
单输出模型（如 FP16 版）也兼容——使用方无感。

## 3. 没有板子先在 PC 上验证（推荐习惯）

脚本支持 `--onnx-model`：用 onnxruntime 在 PC 上跑**完全相同**的
前后处理流程（无需 rknnlite）：

```bash
pip install onnxruntime
python deploy_int8.py photo.jpg --onnx-model yolo26s_split_final.onnx
# 终端会提示: PC 验证模式（ORT CPU 推理，非板端 NPU 性能）
```

另外 `test_deploy_smoke.py` 是"冒烟测试"：不需要板子也不需要模型文件齐全，
用 ONNX 当替身引擎把整条链路（拼装/解码/NMS/坐标还原/单图/批量）过一遍，
全绿说明脚本逻辑没问题——**上板前先跑它，把低级错误消灭在 PC 上**。

## 4. 路径：全部相对解析（板端/PC 通用）

部署和基准脚本的默认路径都是**相对解析**的（没有写死任何机器的绝对路径）：

- 布局假设：`FP16/` 与 `INT8_PRUNED/` 同级。板端典型布局：
  ```
  ~/FP16/                          # FP16 栈 + bus.jpg
  ~/INT8_PRUNED/
  ├── yolo26s_int8_rknn_model/     # INT8 模型 (脚本自动找)
  └── scripts/5_deploy/deploy_int8.py
  ```
- 默认模型路径解析不到时，用 `--model <路径>` 显式指定；
- 图片路径不存在时会明确报错（列出当前工作目录），不会莫名进入摄像头模式。

## 5. 板端耗时怎么读

**两种测法，两个含义**：

| 测法 | 含义 | 用途 |
| --- | --- | --- |
| `deploy_int8.py photo.jpg` 单图 | **单次真实耗时**，含 NPU 首次调用冷启动 | "第一张图"的体感 |
| `benchmark.py --mode board --runs 100` | **稳态性能**：预热 10 轮 + 统计 100 轮，mean/median/p95/FPS | 性能结论、FP16 vs INT8 A/B |

单图数字偏大是正常的（冷启动）；做性能决策一律用 benchmark 的稳态数据。
本项目用户板端单图实测参考：预处理 ~14ms / 推理 ~123ms / 后处理 ~7ms /
合计 ~145ms（ARM CPU 预处理 + NPU 单次推理，含冷启动）。

**A/B 对比 FP16 vs INT8**（INT8 理论上应不慢于 FP16）：

```bash
cd ~/INT8_PRUNED/scripts/4_benchmark
python benchmark.py --mode board --runs 100
# 默认自动加载 FP16/ 与 INT8_PRUNED/ 里的两个 .rknn; 缺失的引擎自动跳过
```

如果 INT8 没比 FP16 快（或慢得反常）：检查 `--core-mask`（是否三核全用）、
NPU 驱动版本、以及模拟器/板端结论是否一致（第 5 课）。

## 6. 常见问题速查

| 现象 | 原因/处理 |
| --- | --- |
| `未找到 rknnlite` | 装 aarch64 wheel（见第 1 节）；板端只支持 rknnlite |
| `图片不存在: xxx` | 路径/工作目录不对——用完整路径或先 cd 到图片目录（脚本会打印当前工作目录） |
| 结果图找不到 | 单图模式结果在**输入图片同目录**（`<原名>_result.jpg`），脚本打印绝对路径；文件管理器记得刷新 |
| 检测不到暗光目标 | INT8 弱响应分数偏低（第 4 课），`--conf` 降到 0.15~0.20，或改用 FP16 模型 |
| 实时窗口打不开 | 板子无显示器属正常，脚本自动转 `--no-show` 并定期打印 FPS |
| build/转换报错 | 转换在 PC 上做（rknn-toolkit2），板端不做转换 |

## 7. 上板验证清单

```
□ 1. PC 冒烟: python test_deploy_smoke.py 全绿
□ 2. PC 验证: deploy_int8.py --onnx-model 跑通, 检测合理
□ 3. 板端单图: deploy_int8.py bus.jpg -> 结果图正确
□ 4. 板端批量: 一个目录跑完, detections.json 合理
□ 5. 板端摄像头: 实时 FPS 达标, 无崩溃
□ 6. 板端基准: benchmark.py --mode board 稳态数据达标
□ 7. A/B: INT8 vs FP16 速度/精度符合预期
```

---

## 自测 3 题

1. 板端为什么只装 rknnlite 就够了？转换和推理分别在哪个环节、哪台机器上做？
2. 单图耗时和 benchmark 稳态耗时为什么差很多？各适用于什么场景？
3. 暗光场景 INT8 检不出目标，有哪些应对手段？

> 参考答案：① 板端只负责"加载 .rknn 跑推理"（rknnlite），转换/量化在 PC 上
> 用 rknn-toolkit2 完成；② 单图含 NPU 冷启动，稳态是预热后的统计——单图看
> 体感，benchmark 做性能决策；③ 降 --conf（0.15~0.20）、或该场景用 FP16、
> 或检查是否命中第 4 课的分数塌缩类问题。

**上一课**：[怎么验证正确性和性能](lesson05_怎么验证正确性和性能.md) ｜
**返回**：[课程总览](README.md)