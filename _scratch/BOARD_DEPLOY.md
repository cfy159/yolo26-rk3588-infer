# YOLO26s INT8 RK3588 板端部署指南

## 概述

| 文件 | 说明 |
|---|---|
| `../yolo26s_int8_rknn_model/yolo26s_int8-rk3588.rknn` | INT8 量化模型（输出拆分版，12.2MB，rk3588） |
| `deploy_int8.py` | 部署脚本（自包含：单图 / 批量 / 摄像头，自动处理三输出拆分） |
| `test_deploy_smoke.py` | PC 冒烟测试（无需板端，ORT 替代引擎验证全链路） |
| `BOARD_DEPLOY.md` | 本文档 |

交付目录位置：`INT8_PRUNED/scripts/5_deploy/`；模型与元数据在 `INT8_PRUNED/yolo26s_int8_rknn_model/`。
模型背景、精度特性、修复史详见 `INT8_PRUNED/README.md`（重点 §7.3 / §7.5 / §8 / §12）。

## 板端前提条件

- RK3588 开发板，NPU 驱动正常（**FP16 版已在板上跑通即满足**）
- 已安装 rknn-toolkit-lite2（`from rknnlite.api import RKNNLite` 可用）。
  未安装时：`pip install rknn_toolkit_lite2-<version>-cp<py>-linux_aarch64.whl`
  （wheel 与 NPU 驱动版本需匹配；脚本找不到 rknnlite 会回退 `rknn.api` 并提示）
- Python 依赖：numpy、opencv（FP16 部署环境已有）

## 拷贝文件到板端

```bash
# PC 上执行（示例：拷到板上 ~/yolo26_int8_deploy/）
scp -r yolo26s_int8_rknn_model deploy_int8.py gx@<板IP>:~/yolo26_int8_deploy/
```

脚本自动找模型（`--model` 可显式指定），按序尝试：
1. 脚本同级 `yolo26s_int8_rknn_model/yolo26s_int8-rk3588.rknn`（板端典型布局：脚本与模型目录并排）
2. 交付目录布局（`scripts/5_deploy/` 的上上级 `yolo26s_int8_rknn_model/`）
3. 当前工作目录

## 用法

```bash
# ── 单图（默认存 <原名>_result.jpg）──
python deploy_int8.py photo.jpg
python deploy_int8.py photo.jpg --conf 0.2 --show     # 暗光场景降阈值 + 弹窗
python deploy_int8.py photo.jpg --json det.json       # JSON 输出（对接下游）
python deploy_int8.py photo.jpg --save-txt            # 另存 YOLO 格式标签

# ── 批量（图片目录 -> <dir>/results_int8/，含 detections.json 汇总）──
python deploy_int8.py workbench_images/

# ── 摄像头 / 视频 / RTSP 实时（FPS 叠加；q 或 Esc 退出）──
python deploy_int8.py 0                               # USB 摄像头 0
python deploy_int8.py rtsp://192.168.x.x/stream --save-video out.mp4
python deploy_int8.py test.mp4 --no-show --print-every 30   # headless 打印
```

常用参数：`--core-mask 0_1_2`（NPU 核选择：0/1/2/0_1/0_1_2/auto）、`--iou 0.7`、
`--max-det 300`、`--agnostic-nms`（跨类别 NMS；默认类别感知，与 FP16 管线一致）、
`--no-nms`、`--imgsz 640`、`--quiet`。

## PC 冒烟测试（部署到板之前）

无需板端/rknnlite：用 onnxruntime 跑真实拆分 ONNX（`yolo26s_split_final.onnx`）
作为替代引擎，验证 assemble_split / 解码 / 坐标还原 / 单图 / 批量 / NMS 分支全链路：

```bash
python test_deploy_smoke.py    # 期望末尾输出 DEPLOY_SMOKE: OK
```

## 与 FP16 部署的差异及建议

1. **速度**：INT8 在 RK3588 NPU 上应快于 FP16——用 `scripts/4_benchmark/benchmark.py
   --mode board` 实测为准（x86 模拟器数字不代表 NPU 性能，见 README §7.5）。
2. **box 精度**：INT8 输出 box 坐标按 [0,640] 量化，精度 ~±1.3px（FP16 无此限制）；
   小目标 box 精度关键时见 README §7.3「原始 offset 输出」变体说明。
3. **暗光/弱响应场景**：INT8 单图 max 分数可降 ~0.1（README §7.5 img_12_orig 案例），
   建议 `--conf` 下调至 0.15~0.20；分数稳定性要求高的场景可用 FP16 版
   （FP16 相对 ONNX 无损：100% 匹配率、IoU 0.997）。
4. **后处理一致性**：本脚本后处理与 FP16/yolo26_rknn 语义一致（top-300 → 类别感知 NMS
   → 坐标还原回原图）；分数取 `output_scores`（NPU sigmoid，分辨率更细）。

## 故障排查

| 现象 | 处理 |
|---|---|
| `模型加载失败: 未找到模型 ...` | `--model` 显式指定 .rknn 路径，或检查目录结构 |
| `未找到 rknnlite/rknn` | 板端安装 rknn-toolkit-lite2（见前提条件） |
| `init_runtime 失败` | rknnlite 版本与 NPU 驱动不匹配，重装配套 wheel |
| 暗光场景 0 检测 | INT8 分数下探属正常（§7.5 案例），下调 `--conf` 或用 FP16 版 |
| 摄像头 FPS 低 | 试 `--core-mask 0_1_2` / `auto`；降低 `--width/--height` |
| 结果框偏移 | 确认输入未经过额外缩放/裁剪（脚本内部做 letterbox 640） |