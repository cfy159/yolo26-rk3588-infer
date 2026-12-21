# YOLO26 结构化剪枝 + INT8 量化 · 操作手册（RK3588）

> 本文只讲**怎么做**：拿到一个训练好的 YOLO26 模型，照着命令一步步走到 RK3588 可部署的 INT8 模型。
> 每一步都给了**命令 / 产物 / 通过标准**。
> 原理（为什么这么剪、量化为什么掉分）、出问题怎么排查 → 见 `docs/`（入门课程 6 篇）；
> 板端部署与 FP16 基线 → 见 `../FP16/README.md`。

---

## 先读：3 条重要事实

| # | 事实 | 对你的影响 |
|---|---|---|
| 1 | 本目录已交付一个**可直接部署**的 INT8 模型（未剪枝 + 输出拆分版） | 只要精度/加速，直接用 `yolo26s_int8_rknn_model/`，**不必剪枝** |
| 2 | 结构化剪枝**零样本（不微调）会掉精度**，本模型上已实测不可用 | 剪枝后**必须用标注数据微调**才能部署；微调是外部训练步骤，本目录不提供 |
| 3 | 脚本按 **YOLO26s（80 类、固定节点名、固定路径）** 预配置 | 换新模型/新机器要改的常量，逐项见 §5 |

---

## 0. 交付物

| 路径 | 内容 |
|---|---|
| `yolo26s_int8_rknn_model/` | ★ RK3588 INT8 模型（输出拆分版）+ `metadata.yaml`，板端直接加载 |
| `pruned_reference/` | R_SCALE=0.25 剪枝产物（ONNX + 通道掩码 + 冗余分析），**微调起点** |
| `scripts/` | 全流程脚本（5 个文件夹，编号 = 工作流顺序） |
| `logs/` | 构建 / 验证 / 失败实验日志归档 |
| `docs/` | 入门课程 6 篇（原理 + 排错） |

---

## 1. 前提条件

**环境**（WSL Ubuntu，conda 环境 `rknn2.0.0`，只读使用）：
`onnx 1.14 / onnxruntime 1.16 / rknn-toolkit2 2.0.0b0 / torch 2.1 / opencv 4.11 / numpy 1.24`

**你要准备的三样东西**：
1. 训练好的 YOLO26 权重 `*.pt`（含 BN 统计量，剪枝重校准要用）；
2. 导出的 ONNX：输入 `[1,3,640,640]` float NCHW，输出 `output0 [1, 4+类别数, 8400]`
   ```bash
   yolo export model=best.pt format=onnx imgsz=640   # ultralytics 导出示例
   ```
3. 几十张**你实际场景**的图片（做量化校准 + 剪枝评分；尽量覆盖暗光/白天等真实分布）。

**目录约定**（脚本内写死的绝对路径；换新机器/模型时改这里）：

| 变量 | 默认值 | 放什么 |
|---|---|---|
| `WORK` | `/home/gx/yolo26_prune` | 输入 `yolo26s.onnx` / `yolo26s.pt`；中间产物（redundancy.json、剪枝 onnx、split onnx） |
| `CALIB` | `/home/gx/yolo26_calibration` | 校准/验证集（由 `make_calibration.py` 生成） |
| 校准源图 | `/home/gx/yolo11_convert_new/datas` + `bus.jpg` | 你的场景原图（改 `make_calibration.py` 的 `SRC_DIRS`/`EXTRA`） |

---

## 2. 完整流程：新模型 → 剪枝 → 量化 → 部署

```
① 导出 ONNX → ② 生成校准集 → ③ 冗余分析 → ④ 结构化剪枝 → ⑤ 微调【外部·必须】
→ ⑥ 输出拆分 → ⑦ INT8 转换 → ⑧ 验证 + 板端部署
```

> **捷径**：若不需要剪枝（只要精度/加速），跳过 ③④⑤，直接对**原模型**做 ⑥⑦——
> 这就是本目录交付的 INT8 模型（未剪枝版）。

### ① 导出 ONNX
用 ultralytics 把训练好的 `.pt` 导出为 ONNX（640×640）。放到 `WORK` 下并命名为 `yolo26s.onnx`
（或按 §5 改脚本里的输入路径）。

### ② 生成校准集
```bash
cd INT8_PRUNED/scripts/2_int8_convert && python make_calibration.py
```
- **产物**：`/home/gx/yolo26_calibration/`（`calib/` `val/` `datasets.txt` `manifest.json`）；每张源图做 7 种增广，随机抽 10 张源图留作验证。
- **通过**：打印 `calib=... val=... holdout_srcs=10`。

### ③ 冗余分析（E/U 打分，只读原模型）
```bash
cd INT8_PRUNED/scripts/1_pruning && python analyze_redundancy.py
```
- **产物**：`/home/gx/yolo26_prune/redundancy.json`（逐层 MACs + 逐通道 E 激活能量 / U 下游读取权重）。
- **作用**：给每个通道打"重要性"分，供下一步决定剪谁。

### ④ 结构化剪枝（图级手术）
```bash
cd INT8_PRUNED/scripts/1_pruning
PRUNE_R_SCALE=0.25 PRUNE_SUFFIX=_ref25 python prune_onnx.py --surgery-only
```
- **产物**：`yolo26s_pruned_ref25.onnx` + `masks_ref25.json`（通道掩码）。
- **通过**：打印"剪枝后 ONNX 已存"，被剪层数 > 0。
- `PRUNE_R_SCALE` 是剪枝力度旋钮（表中配比 × 该系数；`0.25` = 打 25 折，越剪越少）。
- `--surgery-only` 只剪通道、跳过 BN 重校准与验证（快，**不需要 .pt**）；去掉它则会额外做 BN 重校准 + 检测级验证（需要 `.pt`）。
- 只删**整个通道**（保持 NPU 通道对齐），输入通道由生产者掩码自动传播。`pruned_reference/` 已存好 R_SCALE=0.25 的产物作微调起点。

### ⑤ 微调【外部训练步骤·必须】
用你的**标注数据**对剪枝后的模型训练。微调时 BatchNorm 统计量随训练自动更新，无需再依赖本工具链的重校准。
> ⚠️ 本目录无标注数据、不含训练代码，这一步在你的训练环境完成。微调得到新的 `.pt`/ONNX 后继续 ⑥。

### ⑥ 输出拆分手术（修复 INT8 分数塌缩）
把单一 `output0` 拆成三个独立输出（box / logits / scores），避免 box 坐标(0~640)与分数(0~1)挤在同一量化张量导致分数全 0。
```bash
cd INT8_PRUNED/scripts/3_int8_fix && python split_final.py
```
- **产物**：`/home/gx/yolo26_prune/yolo26s_split_final.onnx`（`output_box[1,4,8400]` / `output_logits[1,80,8400]` / `output_scores[1,80,8400]`）。
- **通过**：打印 `SPLIT_SANITY: OK`。
- 不改任何权重/内部计算。若微调后类别数 ≠ 80，需改本脚本的输出 shape（见 §5）。

### ⑦ INT8 量化转换 + 模拟器验证
```bash
cd INT8_PRUNED/scripts/2_int8_convert
ONNX_IN=/home/gx/yolo26_prune/yolo26s_split_final.onnx OUT_NAME=yolo26s_int8 SPLIT=1 python convert_rknn_int8.py
```
- **产物**：`INT8_PRUNED/yolo26s_int8_rknn_model/yolo26s_int8-rk3588.rknn`。
- **通过**：结尾 `CONVERT_INT8: OK`；分类分数不塌缩（max 分数 > 0、检测数与原 ONNX 接近）。
- ⏱ build 约 3–5 分钟；日志里的 `REGTASK` 警告已知无害。
- 量化配置：`target_platform=rk3588`、`quantized_algorithm=normal`、`quantized_method=channel`、校准集 `datasets.txt`。

### ⑧ 验证 + 板端部署
```bash
cd INT8_PRUNED/scripts/4_benchmark
python compare_models.py --limit 10          # 快速冒烟：检测级对比
python benchmark.py --runs 50                # 模拟器基准（耗时≠NPU 性能，仅参考）
python benchmark.py --mode board --runs 200  # 板端真实性能（板子装 rknnlite）
```
- 板端部署（拷 `.rknn` + `deploy_int8.py`，单图/批量/摄像头三模式）见 `../FP16/README.md` 与 `scripts/5_deploy/BOARD_DEPLOY.md`。

---

## 3. 验证怎么算"通过"（检测级口径）

- **正确性**：`compare_models.py` 两两对比，看 IoU≥0.5 同类匹配率、匹配框平均 IoU、检测数、max 分数。
  参考基线：FP16 相对 ONNX 匹配率 100% / IoU 0.997；INT8 拆分版匹配率 ~44% / IoU 0.917（box 精度 ±1.3px + 分数量化噪声所致，检测数/分数分布健康）。
- **性能**：`benchmark.py` 四阶段计时（preprocess/inference/postprocess/total，mean/median/p95 + FPS）。
  ⚠️ 模拟器（sim）耗时是 x86 主机 CPU 时间，**不代表 NPU**；真实性能必须板端 `--mode board`。
- **暗光提醒**：INT8 单图 max 分数可降 ~0.1，弱响应图可能跌破 conf 阈值；暗光场景建议下调 conf（0.15~0.20）或用 FP16 版。

---

## 4. 脚本一览（编号 = 顺序）

| 文件夹 | 核心脚本 | 干什么 |
|---|---|---|
| `1_pruning/` | `analyze_redundancy.py` / `prune_onnx.py` / `macs_report.py` | E/U 冗余分析 / 图级手术剪枝 / MAC 缩减报告 |
| `2_int8_convert/` | `make_calibration.py` / `convert_rknn_int8.py` | 生成校准集 / ONNX→RKNN INT8 + 验证 |
| `3_int8_fix/` | `split_final.py` ★ | 输出拆分手术（修复分数塌缩） |
| `4_benchmark/` | `rknn_common.py` / `benchmark.py` / `compare_models.py` | 基准测试 / 检测级对比（三脚本须同目录） |
| `5_deploy/` | `deploy_int8.py` / `test_deploy_smoke.py` / `BOARD_DEPLOY.md` | 板端部署 / PC 冒烟 / 部署指南 |

---

## 5. 换新模型 / 新机器要改的地方（诚实清单）

脚本是**按交付的 yolo26s 预配置**的，换模型时逐项核对：

| 要改的 | 在哪 | 说明 |
|---|---|---|
| 输入 ONNX 路径 | `prune_onnx.py`/`analyze_redundancy.py`/`split_final.py` 头部 `WORK` + `ORIG_ONNX`/`ONNX` | 指向你的新 onnx（或改名放成 `yolo26s.onnx`） |
| `.pt` 路径 | `prune_onnx.py` 头部 `PT` | BN 重校准要读 `.pt`；`--surgery-only` 不需要 |
| 校准源图 | `make_calibration.py` 的 `SRC_DIRS`/`EXTRA` | 指向你的场景图目录 |
| **类别数** | `split_final.py` 的 `[1,80,8400]` + 后处理 | 写死 80 类 / 8400 anchor；自定义类数**必须改** |
| **架构 / 节点名** | `prune_onnx.py` 的 `BOUND`/`INTERNAL` 正则表 | 按 YOLO26 节点名精确匹配；换架构要重新核对层名 |
| 输出目录 | `convert_rknn_int8.py` 的 `OUT_DIR` | 默认写到本 `INT8_PRUNED/` |

**剪枝力度**：`PRUNE_R_SCALE`（默认 1.0，越小剪得越少）。

---

## 6. 文件清单

```
INT8_PRUNED/
├── README.md                  # 本文（操作手册）
├── yolo26s_int8_rknn_model/   # ★ 交付: RK3588 INT8 模型(输出拆分版) + metadata.yaml
├── pruned_reference/          # 剪枝起点(R_SCALE=0.25): onnx + 掩码 + 冗余分析(需微调)
├── docs/                      # 入门课程 6 篇(原理/怎么做/验证/排错)
├── logs/                      # 构建/验证/失败实验日志
└── scripts/
    ├── 1_pruning/             # analyze_redundancy / prune_onnx / macs_report / check_fold_consistency / dump_sppf
    ├── 2_int8_convert/        # make_calibration / rknn_feasibility / convert_rknn_int8
    ├── 3_int8_fix/            # split_final★ / split_probe / vb_probe / f4_scale_scores / weight_check2 / diag_sig / dbg2 / rgb_diag
    ├── 4_benchmark/           # rknn_common★ / benchmark★ / compare_models★
    └── 5_deploy/              # deploy_int8★ / test_deploy_smoke / BOARD_DEPLOY.md
```
（★ = 核心脚本。）

---

## 7. 延伸阅读（深度内容在这里）

- `docs/` —— 入门课程 6 篇：剪枝/量化是什么、结构化剪枝怎么做、INT8 量化怎么做、
  问题排查与修复（含本项目 INT8 分数塌缩案例全记录）、怎么验证正确性和性能、板端部署。
- `../FP16/README.md` —— 板端部署最简 3 步 + FP16 基线 + 常见问题速查。
- `scripts/5_deploy/BOARD_DEPLOY.md` —— 板端部署细节（前提/拷贝/用法/故障排查）。
- `logs/` —— 所有构建与验证日志（含失败实验），可复现追溯。