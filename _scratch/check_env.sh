#!/bin/bash
# 检查 rknn2.0.0 conda 环境
OUT=/mnt/d/Users/XueLi_G/Desktop/C_work/rk3588_修改/yolo26/_scratch
ENV=/home/gx/miniconda3/envs/rknn2.0.0

{
  echo "=== env dir ==="
  ls "$ENV/bin/" 2>/dev/null | head -5
  echo "=== python version ==="
  "$ENV/bin/python" --version 2>&1
  echo "=== pip list (key pkgs) ==="
  "$ENV/bin/pip" list 2>/dev/null | grep -iE "rknn|torch|onnx|ultralytics|numpy|opencv|protobuf|shapely|fire|textual|psutil|py-cpuinfo|ruamel|scalar"
  echo "=== yolo11_convert_new/convert.py ==="
  cat /home/gx/yolo11_convert_new/convert.py 2>/dev/null
  echo ""
  echo "=== datasets.txt head ==="
  head -5 /home/gx/yolo11_convert_new/datasets.txt 2>/dev/null
  echo "=== datas dir ==="
  ls /home/gx/yolo11_convert_new/datas 2>/dev/null | head -5
  ls /home/gx/yolo11_convert_new/datas 2>/dev/null | wc -l
} > "$OUT/env_info.txt" 2>&1