# -*- coding: utf-8 -*-
"""对比 BGR 喂入 vs RGB 喂入下, 校准集反解激活 σ_new 与 σ_export(=γ/s_fit) 的差距。
若 RGB 下 σ_new 明显更靠近 σ_export, 说明 BGR/RGB 失配是重校准饱和的主因。
对零剪枝(identity)原模型跑校准集, 反解 pre-BN 激活。
"""
import sys
import numpy as np
import onnx
from onnx import numpy_helper, helper
import onnxruntime as ort
import cv2
import torch

WORK = "/home/gx/yolo26_prune"
CALIB = "/home/gx/yolo26_calibration"
MODE = sys.argv[1] if len(sys.argv) > 1 else "both"  # bgr / rgb / both

ck = torch.load(f"{WORK}/yolo26s.pt", map_location="cpu", weights_only=False)
tmodel = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
sd = tmodel.state_dict()
mo = onnx.load(f"{WORK}/yolo26s.onnx")
inits_o = {i.name: numpy_helper.to_array(i) for i in mo.graph.initializer}
conv_nodes = [n for n in mo.graph.node if n.op_type == "Conv"]
node2torch = {}
for n in conv_nodes:
    wi = n.input[1]
    node2torch[n.name] = wi[:-len(".conv.weight")] if wi.endswith(".conv.weight") else wi[:-len(".weight")]

# 全部带 BN 的卷积层
bn_layers = []
for n in conv_nodes:
    tn = node2torch[n.name]
    if f"{tn}.bn.weight" in sd:
        bn_layers.append((n, tn))

# 每层 s_fit, sigma_export=γ/s_fit
info = {}
for n, tn in bn_layers:
    W_t = sd[f"{tn}.conv.weight"].numpy()
    gam = sd[f"{tn}.bn.weight"].numpy()
    W_o = inits_o[n.input[1]]
    num = (W_o * W_t).sum(axis=(1, 2, 3)); den = (W_t * W_t).sum(axis=(1, 2, 3)) + 1e-12
    s_fit = num / den
    sigma_e = gam / np.where(np.abs(s_fit) > 1e-12, s_fit, np.nan)
    info[n.name] = dict(s_fit=s_fit, sigma_e=sigma_e, gam=gam,
                        b_o=inits_o.get(n.input[2]) if len(n.input) > 2 else None,
                        b_t=sd[f"{tn}.conv.bias"].numpy() if f"{tn}.conv.bias" in sd else np.zeros(W_t.shape[0]))

# 扩展会话(原模型, 所有 conv 输出)
conv_outs = [n.output[0] for n in conv_nodes]
m2 = onnx.load_from_string(mo.SerializeToString())
for name in conv_outs:
    m2.graph.output.append(helper.ValueInfoProto(name=name))
sess = ort.InferenceSession(m2.SerializeToString(), providers=["CPUExecutionProvider"])
onames = [o.name for o in sess.get_outputs()]

import json
paths = [l.strip() for l in open(f"{CALIB}/datasets.txt") if l.strip()][:60]

def run_feed(to_rgb):
    sum_u = {}; sum_u2 = {}; cnt = 0
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue
        if to_rgb:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = img.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        outs = dict(zip(onames, sess.run(onames, {"images": x})))
        cnt += 1
        for n, tn in bn_layers:
            v = info[n.name]
            o = np.asarray(outs[n.output[0]], dtype=np.float64)[0]
            b_t = v["b_t"].astype(np.float64)
            t = (v["b_o"] - v["s_fit"] * b_t) if v["b_o"] is not None else None
            if t is None:
                continue
            u = (o - t[:, None, None]) / v["s_fit"][:, None, None]
            mean = u.mean(axis=(1, 2)); sq = (u ** 2).mean(axis=(1, 2))
            sum_u[n.name] = mean if n.name not in sum_u else sum_u[n.name] + mean
            sum_u2[n.name] = sq if n.name not in sum_u2 else sum_u2[n.name] + sq
    res = {}
    for n, tn in bn_layers:
        if n.name not in sum_u:
            continue
        v = info[n.name]
        mu_new = sum_u[n.name] / cnt
        var_new = np.maximum(sum_u2[n.name] / cnt - mu_new ** 2, 1e-8)
        sig_new = np.sqrt(var_new)
        sig_e = v["sigma_e"]
        ratio = sig_new / np.where(np.nan_to_num(sig_e, nan=1) > 1e-12, sig_e, np.nan)
        res[n.name] = (float(np.nanmedian(ratio)), float(np.nanpercentile(np.abs(np.log(np.clip(ratio, 1e-6, None))), 95)))
    return res

rb = run_feed(False) if MODE in ("bgr", "both") else {}
rg = run_feed(True) if MODE in ("rgb", "both") else {}
hdr = f"{'layer':44s} "
if MODE in ("bgr", "both"):
    hdr += f"{'BGR_med':>8s} {'BGR_p95':>8s} "
if MODE in ("rgb", "both"):
    hdr += f"{'RGB_med':>8s} {'RGB_p95':>8s}"
print(hdr)
keys = list(rb.keys()) if rb else list(rg.keys())
# 汇总统计
def summ(d, tag):
    if not d:
        return
    meds = [v[0] for v in d.values()]
    p95s = [v[1] for v in d.values()]
    print(f"[{tag}] 全 {len(d)} 层: σ_new/σ_export 比值 median={np.median(meds):.3f}  "
          f"比值范围=[{min(meds):.3f},{max(meds):.3f}]  |log ratio| p95 median={np.median(p95s):.3f}")
summ(rb, "BGR")
summ(rg, "RGB")
print()
for k in keys[:20]:
    line = f"{k:44s} "
    if rb:
        line += f"{rb[k][0]:8.3f} {rb[k][1]:8.3f} "
    if rg:
        line += f"{rg[k][0]:8.3f} {rg[k][1]:8.3f}"
    print(line)