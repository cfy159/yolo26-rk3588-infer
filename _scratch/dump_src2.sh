#!/bin/bash
set -u
SCRATCH="/mnt/d/Users/XueLi_G/Desktop/C_work/rk3588_修改/yolo26/_scratch"
UL=/home/gx/miniconda3/envs/rknn2.0.0/lib/python3.8/site-packages/ultralytics
mkdir -p "$SCRATCH/ul_src"

# 完整 C2f / C3 / C3k / Bottleneck / PSABlock
sed -n '/^class C2f(/,/^class /p' "$UL/nn/modules/block.py" > "$SCRATCH/ul_src/c2f_full.txt"
sed -n '/^class C3(/,/^class /p' "$UL/nn/modules/block.py" > "$SCRATCH/ul_src/c3_full.txt"
sed -n '/^class C3k(/,/^class /p' "$UL/nn/modules/block.py" > "$SCRATCH/ul_src/c3k_full.txt"
sed -n '/^class Bottleneck/,/^class /p' "$UL/nn/modules/block.py" > "$SCRATCH/ul_src/bottleneck.txt"
sed -n '/^class PSABlock/,/^class /p' "$UL/nn/modules/block.py" > "$SCRATCH/ul_src/psablock.txt"
sed -n '/^class SPPF/,/^class /p' "$UL/nn/modules/block.py" > "$SCRATCH/ul_src/sppf_full.txt"

# Conv / autopad
sed -n '/^class Conv(/,/^class /p' "$UL/nn/modules/conv.py" > "$SCRATCH/ul_src/conv_full.txt"
sed -n '/^def autopad/,/^def /p' "$UL/nn/modules/conv.py" > "$SCRATCH/ul_src/autopad.txt"
sed -n '/^class DFL/,/^class /p' "$UL/nn/modules/head.py" > "$SCRATCH/ul_src/dfl.txt"

# Detect 完整 + parse_model + DetectionModel.forward
sed -n '/^class Detect(/,/^class /p' "$UL/nn/modules/head.py" > "$SCRATCH/ul_src/detect_full.txt"
sed -n '/def parse_model/,/^def /p' "$UL/nn/task.py" > "$SCRATCH/ul_src/parse_model_full.txt"
sed -n '/^class DetectionModel/,/^class /p' "$UL/nn/tasks.py" > "$SCRATCH/ul_src/detection_model_full.txt"

# 各环境 rknn-toolkit2 版本
{
  for e in rknn2.0.0 rknntoolkit2 rknn rknn1.6.0; do
    P=/home/gx/miniconda3/envs/$e/bin/python
    if [ -x "$P" ]; then
      echo "### env=$e  python=$("$P" --version 2>&1)"
      "$P" - <<'PY' 2>&1 | head -3
try:
    import rknn_toolkit2, inspect
    print("  rknn_toolkit2", getattr(rknn_toolkit2,"__version__","?"))
except Exception as ex:
    print("  no rknn_toolkit2:", ex)
try:
    from rknn.api import RKNN
    import rknn.api as a
    print("  rknn.api ok")
except Exception as ex:
    print("  rknn.api err:", ex)
PY
      "$P" -c "import torch;print('  torch',torch.__version__,'cuda',torch.cuda.is_available())" 2>&1 | head -1
      "$P" -c "import onnx;print('  onnx',onnx.__version__)" 2>&1 | head -1
      "$P" -c "import ultralytics;print('  ultralytics',ultralytics.__version__)" 2>&1 | head -1
    fi
  done
} > "$SCRATCH/envs_rknn.txt" 2>&1

# COCO val2017 大小与下载速度
{
  echo "=== val2017.zip headers ==="
  timeout 20 curl -sI http://images.cocodataset.org/zips/val2017.zip 2>&1 | grep -iE "content-length|HTTP"
  echo "=== instances_val2017.json ==="
  timeout 20 curl -sI http://images.cocodataset.org/annotations/annotations_trainval2017.zip 2>&1 | grep -iE "content-length|HTTP"
  echo "=== speed test (download 8MB of val2017.zip) ==="
  timeout 40 curl -s -r 0-8000000 -o /tmp/coco_speed.bin -w "downloaded=%{size_download} bytes speed=%{speed_download} B/s time=%{time_total}s\n" http://images.cocodataset.org/zips/val2017.zip 2>&1
  ls -la /tmp/coco_speed.bin 2>&1
} > "$SCRATCH/coco_speed.txt" 2>&1

echo DONE