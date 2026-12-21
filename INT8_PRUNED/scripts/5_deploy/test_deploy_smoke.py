# -*- coding: utf-8 -*-
"""deploy_int8.py PC 冒烟测试（无需板端/rknnlite）。

用 onnxruntime 跑真实 INT8 拆分 ONNX (yolo26s_split_final.onnx) 作为 stub 引擎
（模拟 rknnlite 的三输出返回），验证 assemble_split/decode/坐标还原/单图/批量/
NMS 分支全链路。在 PC (x86) 或 WSL 上运行:
    python test_deploy_smoke.py
"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

import deploy_int8 as D

SPLIT_ONNX = str(Path.home() / "yolo26_prune" / "yolo26s_split_final.onnx")
VAL = str(Path.home() / "yolo26_calibration" / "val")


class StubEngine:
    """模拟 rknnlite: 输入 uint8 NHWC, 返回拆分版三输出 (ORT 跑拆分 ONNX)。"""

    def __init__(self):
        self.sess = ort.InferenceSession(SPLIT_ONNX, providers=["CPUExecutionProvider"])

    def inference(self, x):
        img = x[0].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        return self.sess.run(None, {"images": img})

    def release(self):
        pass


def main():
    det = D.Int8Detector(engine=StubEngine(), conf=0.25)

    # 1) detect() 基本链路 + 坐标还原正确性
    img_path = f"{VAL}/img_12_orig.jpg"
    img = cv2.imread(img_path)
    dets = det.detect(img)
    print(f"[1] detect(): {len(dets)} 个目标")
    for xyxy, conf, cid in dets:
        print(f"    {D.COCO_NAMES[cid]} conf={conf:.3f} xyxy={np.round(xyxy, 1)}")
    print(f"    timings: {{k: round(v,2) for ...}} -> " +
          ", ".join(f"{k}={v:.2f}ms" for k, v in det.last_timings.items()))

    # 坐标还原核对: 手动 640 尺度 decode -> 还原, 应与 detect() 一致
    rgb, r, left, top = D.letterbox_np(img, 640)
    outs = StubEngine().inference(np.ascontiguousarray(rgb[None].astype(np.uint8)))
    out0 = D.assemble_split(outs)
    print(f"[2] assemble_split: out0 shape={out0.shape} (期望 (1,84,8400))")
    b640, c640, l640 = D.decode_predictions(out0, 0.25, 0.7)
    restored = (b640 - np.array([left, top, left, top], np.float32)) / r if len(b640) else b640
    if len(restored):  # detect() 会裁剪到图像边界, 手动核对同样裁剪
        h0, w0 = img.shape[:2]
        restored[:, [0, 2]] = restored[:, [0, 2]].clip(0, w0)
        restored[:, [1, 3]] = restored[:, [1, 3]].clip(0, h0)
    if len(dets) == len(b640) and len(dets) > 0:
        diff = max(np.abs(np.array([d[0] for d in dets]) - restored).max(), 1e-9)
        print(f"[3] 坐标还原核对: max diff={diff:.4f}px (应 <0.01)  conf一致性="
              f"{np.allclose([d[1] for d in dets], c640)}")
    else:
        print(f"[3] 数量不一致: detect={len(dets)} manual={len(b640)}")

    # 2) 单图模式 (结果图 + YOLO txt + JSON)
    args = argparse.Namespace(source=img_path, output="/tmp/deploy_test_result.jpg",
                              save_txt=True, json="/tmp/deploy_test.json", show=False,
                              conf=0.25)
    rc = D.run_single(det, args)
    print(f"[4] run_single rc={rc}  结果图存在={Path('/tmp/deploy_test_result.jpg').exists()}  "
          f"txt存在={Path('/tmp/deploy_test_result.txt').exists()}")
    print("    json: " + Path("/tmp/deploy_test.json").read_text(encoding="utf-8")[:220].replace("\n", " "))

    # 3) 批量模式 (3 张临时目录)
    tmp_src = Path("/tmp/deploy_batch_src")
    tmp_src.mkdir(exist_ok=True)
    for p in [f"{VAL}/img_12_orig.jpg", f"{VAL}/img_12_flip.jpg", f"{VAL}/img_12_crop80.jpg"]:
        if Path(p).exists():
            shutil.copy(p, tmp_src)
    args2 = argparse.Namespace(source=str(tmp_src), output_dir="/tmp/deploy_batch_out",
                               conf=0.25)
    rc2 = D.run_batch(det, args2)
    out_files = sorted(Path("/tmp/deploy_batch_out").glob("*_result*"))
    print(f"[5] run_batch rc={rc2}  输出文件={len(out_files)}  "
          f"detections.json存在={Path('/tmp/deploy_batch_out/detections.json').exists()}")

    # 4) agnostic-nms 分支 + 无 NMS 分支不崩
    det2 = D.Int8Detector(engine=StubEngine(), conf=0.25, class_agnostic_nms=True)
    d2 = det2.detect(img)
    det3 = D.Int8Detector(engine=StubEngine(), conf=0.25, use_nms=False)
    d3 = det3.detect(img)
    print(f"[6] agnostic-nms: {len(d2)} 个; no-nms: {len(d3)} 个 (no-nms >= 类别感知 应成立: "
          f"{len(d3) >= len(d2)})")

    print("\nDEPLOY_SMOKE: OK")


if __name__ == "__main__":
    main()