# -*- coding: utf-8 -*-
"""按掩码对齐的逐层对比: 原始 ONNX vs 手术 ONNX(未重校准)。

对每个 Conv 输出张量: orig[:, kept] vs surgery(剪枝后通道数 = len(kept)),
计算 cosine 与范数比(||surgery||/||orig_kept||)。用途: 定位特征损伤从哪一层
开始、如何随深度复合。mask=None 的张量(注意力区域)按全张量直接比。
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort
import cv2

WORK = "/home/gx/yolo26_prune"
CALIB = "/home/gx/yolo26_calibration"
SUF = sys.argv[1] if len(sys.argv) > 1 else ""
ORIG = f"{WORK}/yolo26s.onnx"
N_IMG = int(sys.argv[2]) if len(sys.argv) > 2 else 8
SURG = f"{WORK}/yolo26s_surgery{SUF}.onnx"
MASKS = f"{WORK}/masks{SUF}.json"

masks = json.load(open(MASKS))

def extended_session(path, extra):
    m = onnx.load(path)
    for name in extra:
        m.graph.output.append(helper.ValueInfoProto(name=name))
    sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    return sess, [o.name for o in sess.get_outputs()]

paths = [l.strip() for l in open(f"{CALIB}/datasets.txt") if l.strip()][:N_IMG]
xs = []
for p in paths:
    img = cv2.imread(p)
    xs.append(img.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)

mo = onnx.load(ORIG)
conv_nodes = [n for n in mo.graph.node if n.op_type == "Conv"]
conv_outs = [n.output[0] for n in conv_nodes]
so, onames = extended_session(ORIG, conv_outs)
ss, snames = extended_session(SURG, conv_outs)

acc = {t: [] for t in conv_outs}
for x in xs:
    oo = dict(zip(onames, so.run(onames, {"images": x})))
    po = dict(zip(snames, ss.run(snames, {"images": x})))
    for n in conv_nodes:
        t = n.output[0]
        a = np.asarray(oo[t]); b = np.asarray(po[t])
        mk = masks.get(t)
        if mk is not None:
            mk = np.asarray(mk)
            a = a[:, mk]
        if a.shape != b.shape:
            acc[t].append((float("nan"), float("nan"), a.shape, b.shape))
            continue
        af = a.reshape(-1).astype(np.float64); bf = b.reshape(-1).astype(np.float64)
        cos = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
        ratio = float(np.linalg.norm(bf) / (np.linalg.norm(af) + 1e-12))
        acc[t].append((cos, ratio, None, None))

print(f"{'layer':52s} {'origC':>6s} {'keptC':>6s} {'cosine':>8s} {'norm ratio':>10s}")
first_bad = None
rows = []
oo0 = dict(zip(onames, so.run(onames, {"images": xs[0]})))  # 取原始通道数
for n in conv_nodes:
    t = n.output[0]
    v = acc[t]
    cos = float(np.nanmean([z[0] for z in v]))
    ratio = float(np.nanmean([z[1] for z in v]))
    mk = masks.get(t)
    oc = oo0[t].shape[1]
    kc = len(mk) if mk is not None else oc
    tag = ""
    if kc < oc:
        tag += " [剪]"
    if not np.isnan(cos) and (cos < 0.95 or ratio < 0.7 or ratio > 1.4):
        tag += " <== 损伤"
        if first_bad is None:
            first_bad = n.name
    rows.append((cos, ratio))
    print(f"{n.name:52s} {oc:6d} {kc:6d} {cos:8.4f} {ratio:10.4f}{tag}")

print()
print("first damaged layer (topological):", first_bad)
bad = [(c, conv_nodes[i].name) for i, (c, r) in enumerate(rows) if not np.isnan(c) and (c < 0.9 or r < 0.5 or r > 2.0)]
bad.sort()
print("worst cosine layers:")
for c, nm in bad[:15]:
    print(f"  {c:.4f}  {nm}")
