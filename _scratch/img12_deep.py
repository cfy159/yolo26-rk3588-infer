# -*- coding: utf-8 -*-
"""img_12_orig 深挖: int8 的 output_scores 路径 vs logits→CPU sigmoid 路径 vs ONNX 参考。
一次 build 同时输出三条路径的 top5 与检测数, 判定:
  - CPU-sigmoid ≈ onnx 而 output_scores 低 => NPU sigmoid(LUT) 误差 => 交付推荐 logits 路径
  - 两者都低 => 该图 logits 在 int8 下退化 (查 build 一致性/分布)
  - 与 compare 运行结果不一致 => build 非确定性
"""
import numpy as np
import cv2
import rknn_common as C

IMG = "/home/gx/yolo26_calibration/val/img_12_orig.jpg"

import onnxruntime as ort
so = ort.InferenceSession(C.DEF_ONNX, providers=["CPUExecutionProvider"])
img = cv2.imread(IMG)
rgb, _, _, _ = C.letterbox_np(img, 640)
x = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
o0 = so.run(None, {"images": x})[0]
onx_scores = o0[0, 4:].reshape(-1)
print(f"ONNX     : max={onx_scores.max():.4f} top5={np.sort(onx_scores)[-5:][::-1].round(4)}")

eng = C.make_engine("int8", "sim", C.default_paths())
p = eng.preprocess(img)
raw = eng.infer(p)
box = np.asarray(raw[0], np.float32)
logits = np.asarray(raw[1], np.float32)
scores = np.asarray(raw[2], np.float32)
sc_cpu = 1.0 / (1.0 + np.exp(-logits))

s_scores = scores.reshape(-1); s_cpu = sc_cpu.reshape(-1); s_logit = logits.reshape(-1)
print(f"int8 scores(output_scores): max={s_scores.max():.4f} top5={np.sort(s_scores)[-5:][::-1].round(4)}")
print(f"int8 CPU-sigmoid(logits) : max={s_cpu.max():.4f} top5={np.sort(s_cpu)[-5:][::-1].round(4)}")
print(f"int8 logits              : max={s_logit.max():.4f} top5={np.sort(s_logit)[-5:][::-1].round(4)} "
      f"min={s_logit.min():.2f}")

b1, c1, _ = C.decode(np.concatenate([box, scores], 1), 0.25)
b2, c2, _ = C.decode(np.concatenate([box, sc_cpu], 1), 0.25)
b3, c3, _ = C.decode(o0, 0.25)
print(f"检测数@0.25: output_scores路径={len(b1)}  logits路径={len(b2)}  onnx={len(b3)}")
eng.release()
print("IMG12_DEEP: OK")