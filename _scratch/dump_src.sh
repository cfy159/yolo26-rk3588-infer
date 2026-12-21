#!/bin/bash
# 导出 ultralytics 关键模块源码 + 检查用户图片 + COCO 网络测试（只读）
set -u
SCRATCH="/mnt/d/Users/XueLi_G/Desktop/C_work/rk3588_修改/yolo26/_scratch"
UL=/home/gx/miniconda3/envs/rknn2.0.0/lib/python3.8/site-packages/ultralytics

mkdir -p "$SCRATCH/ul_src"

# 关键模块源码
grep -n "class Conv\b" -A 40 "$UL/nn/modules/conv.py" > "$SCRATCH/ul_src/conv_class.txt" 2>&1
sed -n '/^class C3k2/,/^class /p' "$UL/nn/modules/block.py" > "$SCRATCH/ul_src/c3k2.txt" 2>&1
sed -n '/^class C2PSA/,/^class /p' "$UL/nn/modules/block.py" > "$SCRATCH/ul_src/c2psa.txt" 2>&1
sed -n '/^class C2f/,/^class /p' "$UL/nn/modules/block.py" | head -60 > "$SCRATCH/ul_src/c2f_ref.txt" 2>&1
sed -n '/^class SPPF/,/^class /p' "$UL/nn/modules/block.py" > "$SCRATCH/ul_src/sppf.txt" 2>&1
sed -n '/^class PSA/,/^class /p' "$UL/nn/modules/block.py" > "$SCRATCH/ul_src/psa.txt" 2>&1
sed -n '/^class A2C2f/,/^class /p' "$UL/nn/modules/block.py" > "$SCRATCH/ul_src/a2c2f.txt" 2>&1
# Detect 头
sed -n '/^class Detect/,/^class /p' "$UL/nn/modules/head.py" | head -150 > "$SCRATCH/ul_src/detect_head.txt" 2>&1
# 模型 build/forward 中通道如何传递
sed -n '/^class DetectionModel/,/^class /p' "$UL/nn/tasks.py" | head -120 > "$SCRATCH/ul_src/detection_model.txt" 2>&1
grep -n "def forward" -A 30 "$UL/nn/tasks.py" | head -60 > "$SCRATCH/ul_src/tasks_forward.txt" 2>&1
# parse_model 中如何解析 yaml（通道计算）
grep -n "def parse_model" -A 120 "$UL/nn/task.py" > "$SCRATCH/ul_src/parse_model.txt" 2>&1

# 用户图片样例
cp /home/gx/yolo11_convert_new/datas/img_1.jpg "$SCRATCH/sample_img1.jpg" 2>/dev/null
cp /home/gx/yolo11_convert_new/datas/img_30.jpg "$SCRATCH/sample_img30.jpg" 2>/dev/null
ls /home/gx/yolo11_convert_new/datas/ > "$SCRATCH/datas_list.txt" 2>&1

# COCO / 常见图床连通性
{
  echo "=== cocodataset ==="
  timeout 12 curl -sI http://images.cocodataset.org/zips/val2017.zip 2>&1 | head -4
  echo "=== github ==="
  timeout 12 curl -sI https://github.com 2>&1 | head -2
  echo "=== gitee ==="
  timeout 12 curl -sI https://gitee.com 2>&1 | head -2
  echo "=== hf-mirror ==="
  timeout 12 curl -sI https://hf-mirror.com 2>&1 | head -2
} > "$SCRATCH/net_test.txt" 2>&1

echo DONE