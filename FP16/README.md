# YOLO26 RK3588 操作手册（最简版）

这个目录能帮你做两件事：

1. **把现成的 FP16 模型部署到 RK3588 板端跑推理**（最常用，3 步）
2. **新训练的模型 → 结构化剪枝 → INT8 量化 → 上板**（完整流程，见第二节）

原理讲解和排错思路见 `../INT8_PRUNED/docs/`（入门课程）；剪枝+量化的完整操作手册见 `../INT8_PRUNED/README.md`。

---

## 一、板端部署（最简 3 步）

**第 1 步：板端装依赖**（aarch64，wheel 版本要与 NPU 驱动匹配）

```bash
pip install rknn_toolkit_lite2-<version>-cp<py>-linux_aarch64.whl
# wheel 下载: https://github.com/airockchip/rknn-toolkit2/tree/master/rknn-toolkit-lite2/packages
pip install -r requirements.txt
```

**第 2 步：拷贝到板子**（保持相对路径不变）

```
yolo26_rknn/  detect_image.py  detect_camera.py  benchmark.py  bus.jpg  yolo26s_rknn_model/
```

**第 3 步：运行**

```bash
python detect_image.py bus.jpg             # 单图 -> bus_result.jpg
python detect_camera.py 0                  # 摄像头实时（无显示器自动 --no-show）
python benchmark.py bus.jpg --runs 100     # 耗时统计（预热 + 均值/P95/FPS）
```

**怎么算成功**：结果图上框和标签正确；benchmark 输出 mean/median/p95/FPS 正常。

没有板子时可在 PC 上先验证同一套前后处理：

```bash
pip install onnxruntime
python detect_image.py bus.jpg --onnx-model yolo26s.onnx
```

---

## 二、新模型：结构化剪枝 + INT8 量化（完整流程）

工具都在 `../INT8_PRUNED/scripts/`（按工作流编号 1→5）。
**首次使用**：把脚本拷到你的工作目录，改脚本顶部的 `WORK`/`CALIB`/模型文件名常量
（如 `yolo26s.onnx` → 你的新模型名）。适用于 YOLO26 系列（s/m/n/l/x 同构）。
环境：WSL/Linux + onnx + onnxruntime + torch + rknn-toolkit2（配置见 `../INT8_PRUNED/README.md` §1）。

```bash
# 0) 导出 ONNX（训练机上）
yolo export model=best.pt format=onnx

# 1) 校准集（301 张校准图 + 70 张验证图；校准图要与部署场景相似）
cd ../INT8_PRUNED/scripts/2_int8_convert && python make_calibration.py
#    验证: 目录生成 datasets.txt / manifest.json

# 2) 冗余分析（找出每个通道的"重要性" E/U 分数）
cd ../1_pruning && python analyze_redundancy.py
#    验证: 生成 redundancy.json（逐层 macs/通道 E/U）

# 3) 结构化剪枝（R_SCALE=0.25 是剪枝比例旋钮；--surgery-only 只动权重不重校准）
PRUNE_R_SCALE=0.25 python prune_onnx.py --surgery-only
#    产物: yolo26s_pruned.onnx + masks.json
python macs_report.py          # 验证: MACs 缩减符合预期（r25 约 -25%）

# 4) 微调（强烈建议）：用业务标注数据微调剪枝模型，然后重新导出 ONNX
#    不微调直接部署会掉精度（剪枝改变了特征分布）

# 5) 输出拆分手术（YOLO26 单输出格式做 INT8 必做，防止检测分数塌缩）
cd ../3_int8_fix && python split_final.py
#    产物: yolo26s_split_final.onnx（output0 拆成 box/logits/scores 三输出）

# 6) INT8 量化转换（ONNX -> RKNN，自带模拟器端到端验证）
cd ../2_int8_convert
ONNX_IN=yolo26s_split_final.onnx OUT_NAME=yolo26s_int8 SPLIT=1 python convert_rknn_int8.py
#    产物: yolo26s_int8-rk3588.rknn + metadata.yaml
#    验证: 日志末尾"模拟器验证"与 ONNX 检测一致

# 7) 基准与对比验证（sim 模拟器 + board 板端双模式）
cd ../4_benchmark
python benchmark.py --mode board --runs 100        # 板端稳态耗时（FP16 vs INT8）
python compare_models.py --limit 70                # 检测级对比（匹配率/IoU/分数）

# 8) 板端部署：见 ../INT8_PRUNED/scripts/5_deploy/BOARD_DEPLOY.md
```

**怎么算成功**（每步的"验证"列）：MACs 下降 → 微调后精度不降 → 模拟器验证一致 →
板端 FP16/INT8 检测与 ONNX 基准高度匹配 → 耗时达到预期。

---

## 三、常见问题速查

| 现象 | 处理 |
| --- | --- |
| 板端提示未找到 rknnlite | 装与 NPU 驱动匹配的 aarch64 wheel（只支持 rknnlite，无其他 API） |
| INT8 检测分数偏低/掉检测 | 输出拆分手术已内置（流程第 5 步）；暗光场景把 `--conf` 降到 0.15~0.20，或改用 FP16 |
| 单图耗时偏慢 | 单图含 NPU 冷启动属正常；稳态性能用 `benchmark.py --mode board` |
| 脚本找不到文件 | 本目录脚本默认路径全部相对解析（FP16/ 与 INT8_PRUNED/ 同级布局）；显式传路径亦可 |

---

## 四、延伸阅读

- `../INT8_PRUNED/docs/` —— **入门课程**（6 课，零基础可读：剪枝/量化原理、怎么做、怎么验证、出问题怎么排查）
- `../INT8_PRUNED/README.md` —— 剪枝 + 量化操作手册（新模型 → .rknn 全流程命令 + 验证标准）
- `../INT8_PRUNED/scripts/5_deploy/BOARD_DEPLOY.md` —— 板端部署指南
- 参考项目：[yolo26_onnx_rknn](https://github.com/cqu20160901/yolo26_onnx_rknn)、
  [yolo26_rknn_Cplusplus](https://github.com/cqu20160901/yolo26_rknn_Cplusplus)、
  [Ultralytics](https://github.com/ultralytics/ultralytics)