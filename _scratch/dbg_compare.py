# -*- coding: utf-8 -*-
"""逐层对比 原模型 vs 剪枝模型 的中间激活, 定位手术出错的层。"""
import json
import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort
import cv2

WORK = "/home/gx/yolo26_prune"
ORIG = f"{WORK}/yolo26s.onnx"
PRUN = f"{WORK}/yolo26s_pruned.onnx"

def ext_session(path):
    m = onnx.load(path)
    for n in m.graph.node:
        if n.op_type == "Conv":
            m.graph.output.append(helper.ValueInfoProto(name=n.output[0]))
    s = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    return s, [o.name for o in s.get_outputs()]

def load(p):
    img = cv2.imread(p)
    h, w = img.shape[:2]
    r = min(640 / w, 640 / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[(640 - nh) // 2:(640 - nh) // 2 + nh, (640 - nw) // 2:(640 - nw) // 2 + nw] = cv2.resize(img, (nw, nh))
    return canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0

so, no = ext_session(ORIG)
sp, np_ = ext_session(PRUN)
paths = ["/home/gx/yolo26_prune/bus.jpg"]
paths += [l.strip() for l in open("/home/gx/yolo26_calibration/datasets.txt")][:3]

common = [n for n in no if n in set(np_)]
worst = []
for p in paths:
    x = load(p)
    ao = dict(zip(no, so.run(no, {"images": x})))
    ap = dict(zip(np_, sp.run(np_, {"images": x})))
    for name in common:
        a, b = np.asarray(ao[name], np.float64).reshape(-1), np.asarray(ap[name], np.float64).reshape(-1)
        if a.shape != b.shape:
            worst.append((name, -1.0, "shape %s vs %s" % (a.shape, b.shape)))
            continue
        c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        worst.append((name, c, ""))
worst.sort(key=lambda t: (t[1] if t[1] == t[1] else 9))
print("== 最差 25 个张量 (按 cosine 升序) ==")
for name, c, extra in worst[:25]:
    print(f"{c:8.5f}  {name} {extra}")
print("== cosine<0.99 的张量(按图序) ==")
order = {n: i for i, n in enumerate(no)}
for name, c, extra in sorted([w for w in worst if w[1] < 0.99], key=lambda t: order.get(t[0], 0)):
    print(f"{c:8.5f}  {name} {extra}")