#!/bin/bash
# 在 WSL 中运行模型结构检查 + 环境勘察（只读，不修改环境）
set -u
SCRATCH="/mnt/d/Users/XueLi_G/Desktop/C_work/rk3588_修改/yolo26/_scratch"
WORK=/home/gx/yolo26_prune
ENVBIN=/home/gx/miniconda3/envs/rknn2.0.0/bin

mkdir -p "$WORK"
cp -n "/mnt/d/Users/XueLi_G/Desktop/C_work/rk3588_修改/yolo26/FP16/yolo26s.onnx" "$WORK/" 2>/dev/null
cp -n "/mnt/d/Users/XueLi_G/Desktop/C_work/rk3588_修改/yolo26/FP16/yolo26s.pt" "$WORK/" 2>/dev/null
cp -n "/mnt/d/Users/XueLi_G/Desktop/C_work/rk3588_修改/yolo26/FP16/bus.jpg" "$WORK/" 2>/dev/null
cp -f "$SCRATCH/inspect_model.py" "$WORK/"

cd "$WORK" || exit 1
"$ENVBIN/python" inspect_model.py > "$SCRATCH/inspect_run.log" 2>&1
echo "inspect exit=$?" >> "$SCRATCH/inspect_run.log"

{
  echo "=== GPU ==="
  nvidia-smi 2>&1 | head -12
  echo "=== 用户目录里与 yolo26/rknn 转换相关的脚本 ==="
  find /home/gx -maxdepth 3 \( -iname "*yolo26*" -o -iname "*convert*.py" \) 2>/dev/null | grep -v miniconda | head -20
  echo "=== 可能的数据集目录 ==="
  find /home/gx -maxdepth 3 -type d \( -iname "*coco*" -o -iname "datasets" -o -iname "datas" \) 2>/dev/null | grep -v miniconda | head -10
  echo "=== yolo11_convert_new/datas 图片概览 ==="
  ls /home/gx/yolo11_convert_new/datas | head -8
  ls /home/gx/yolo11_convert_new/datas | wc -l
  echo "=== rknn-toolkit2 版本细节 ==="
  "$ENVBIN/python" -c "import rknn; print(rknn.__file__)" 2>&1
  "$ENVBIN/pip" show rknn-toolkit2 2>/dev/null | head -4
} > "$SCRATCH/env_probe.txt" 2>&1
echo DONE