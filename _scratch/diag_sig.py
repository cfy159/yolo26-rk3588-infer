# -*- coding: utf-8 -*-
"""诊断: 关键层的 BN 统计量对比。
sigma_pt  = .pt running_var (理论)
s_fit     = ONNX 折叠权重对 torch 权重的最小二乘尺度 (实际折叠尺度)
sigma_e   = gamma / s_fit (与 ONNX 折叠自洽的旧 sigma)
sigma_new = 在剪枝图上跑校准集, 反解 pre-BN 激活后的 sigma
若 sigma_new ≈ sigma_e => 该层分布没怎么变, 重校准应近似 no-op;
若 sigma_new 远离 sigma_e => 分布真的变了(或反解有误)。
"""
import json, sys
import numpy as np
import onnx
from onnx import numpy_helper, helper
import onnxruntime as ort
import cv2
import torch

WORK = "/home/gx/yolo26_prune"
CALIB = "/home/gx/yolo26_calibration"
SUF = sys.argv[1] if len(sys.argv) > 1 else "_nr35"

ck = torch.load(f"{WORK}/yolo26s.pt", map_location="cpu", weights_only=False)
tmodel = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
sd = tmodel.state_dict()

mo = onnx.load(f"{WORK}/yolo26s.onnx")
inits_o = {i.name: numpy_helper.to_array(i) for i in mo.graph.initializer}
conv_nodes = [n for n in mo.graph.node if n.op_type == "Conv"]

# 节点 -> torch 路径 (经权重初始化器名)
node2torch = {}
for n in conv_nodes:
    wi = n.input[1]
    node2torch[n.name] = wi[:-len(".conv.weight")] if wi.endswith(".conv.weight") else wi[:-len(".weight")]

TARGETS = [
    "/model.0/conv/Conv", "/model.5/conv/Conv", "/model.10/cv1/conv/Conv",
    "/model.16/cv2/conv/Conv", "/model.19/cv2/conv/Conv", "/model.22/cv2/conv/Conv",
    "/model.23/cv2.2/cv2.2.0/conv/Conv", "/model.23/cv3.1/cv3.1.0/cv3.1.0.0/conv/Conv",
    "/model.23/cv3.1/cv3.1.0/cv3.1.0.1/conv/Conv",
]

# 1) 原图: s_fit, sigma_pt, sigma_e
print(f"{'layer':44s} {'|s_th|max':>9s} {'|s_fit|max':>10s} {'sig_pt med':>10s} {'sig_e med':>9s} {'resid':>8s}")
info = {}
for n in conv_nodes:
    if n.name not in TARGETS:
        continue
    tn = node2torch[n.name]
    W_t = sd[f"{tn}.conv.weight"].numpy()
    gam = sd[f"{tn}.bn.weight"].numpy()
    var = sd[f"{tn}.bn.running_var"].numpy()
    sigma_pt = np.sqrt(var + 1e-5)
    s_th = gam / sigma_pt
    W_o = inits_o[n.input[1]]
    num = (W_o * W_t).sum(axis=(1, 2, 3)); den = (W_t * W_t).sum(axis=(1, 2, 3)) + 1e-12
    s_fit = num / den
    resid = np.abs(W_o - s_fit[:, None, None, None] * W_t).max() / (np.abs(W_o).max() + 1e-12)
    sigma_e = gam / np.where(np.abs(s_fit) > 1e-12, s_fit, np.nan)
    info[n.name] = dict(s_fit=s_fit, sigma_pt=sigma_pt, sigma_e=sigma_e, gam=gam)
    print(f"{n.name:44s} {np.abs(s_th).max():9.2f} {np.abs(s_fit).max():10.2f} "
          f"{np.median(sigma_pt):10.4f} {np.nanmedian(sigma_e):9.4f} {resid:8.2e}")

# 2) 剪枝图 + 校准集: sigma_new (反解)
masks = json.load(open(f"{WORK}/masks{SUF}.json"))
mp = onnx.load(f"{WORK}/yolo26s_pruned{SUF}.onnx")
tset = {n.output[0]: n.name for n in conv_nodes}
extra = [n.output[0] for n in conv_nodes if n.name in TARGETS]
for name in extra:
    mp.graph.output.append(helper.ValueInfoProto(name=name))
sess = ort.InferenceSession(mp.SerializeToString(), providers=["CPUExecutionProvider"])
onames = [o.name for o in sess.get_outputs()]

paths = [l.strip() for l in open(f"{CALIB}/datasets.txt") if l.strip()][:30]
sum_u = {}; sum_u2 = {}; cnt = 0
for p in paths:
    img = cv2.imread(p)
    if img is None:
        continue
    x = img.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    outs = dict(zip(onames, sess.run(onames, {"images": x})))
    cnt += 1
    for n in conv_nodes:
        if n.name not in TARGETS:
            continue
        tn = n.output[0]
        if tn not in outs:
            continue
        v = info[n.name]
        mk = masks.get(tn)
        mk = np.arange(len(v["s_fit"])) if mk is None else np.asarray(mk)
        # 反解需要 s,t: 重新算 t (b_o - s*b_t)
        b_t = sd.get(f"{node2torch[n.name]}.conv.bias")
        b_t = b_t.numpy().astype(np.float64) if b_t is not None else np.zeros(len(v["s_fit"]))
        b_o = inits_o.get(n.input[2])
        if b_o is not None:
            t = b_o - v["s_fit"] * b_t
        else:
            # 无 bias 输入(理论上不存在于 BN 层): 用 beta - s*mu 近似, 仅诊断
            bet = sd[f"{node2torch[n.name]}.bn.bias"].numpy().astype(np.float64)
            t = bet - v["s_fit"] * sd[f"{node2torch[n.name]}.bn.running_mean"].numpy()
        u = (np.asarray(outs[tn], dtype=np.float64)[0] - t[mk][:, None, None]) / v["s_fit"][mk][:, None, None]
        mean = u.mean(axis=(1, 2)); sq = (u ** 2).mean(axis=(1, 2))
        sum_u[n.name] = mean if n.name not in sum_u else sum_u[n.name] + mean
        sum_u2[n.name] = sq if n.name not in sum_u2 else sum_u2[n.name] + sq
print()
print(f"{'layer':44s} {'sig_new med':>11s} {'sig_e med':>9s} {'ratio med':>9s} {'|log ratio| p95':>15s}")
for n in conv_nodes:
    if n.name not in TARGETS or n.name not in sum_u:
        continue
    v = info[n.name]
    mu_new = sum_u[n.name] / cnt
    var_new = np.maximum(sum_u2[n.name] / cnt - mu_new ** 2, 1e-8)
    sig_new = np.sqrt(var_new)
    mk_n = len(sig_new)
    sig_e_k = v["sigma_e"][:mk_n] if len(v["sigma_e"]) == mk_n else v["sigma_e"]
    ratio = sig_new / np.where(np.nan_to_num(sig_e_k, nan=1.0) > 1e-12, sig_e_k, np.nan)
    lr = np.abs(np.log(np.clip(ratio, 1e-6, None)))
    print(f"{n.name:44s} {np.median(sig_new):11.4f} {np.nanmedian(sig_e_k):9.4f} "
          f"{np.nanmedian(ratio):9.3f} {np.nanpercentile(lr, 95):15.3f}")