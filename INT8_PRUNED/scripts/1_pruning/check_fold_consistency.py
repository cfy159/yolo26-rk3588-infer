# -*- coding: utf-8 -*-
"""检查 .pt BN 统计量与 ONNX 实际折叠是否自洽。
若 ONNX conv bias b_o = s*b_t + beta - s*mu (s=gamma/sigma, 用 .pt 统计量),
则重校准再折叠的输入就是对的; 若残差大, 说明导出时用的统计量 != .pt 里的,
重校准会系统性错位 -> logit 平移 -> sigmoid 饱和。
"""
import numpy as np
import onnx
from onnx import numpy_helper
import torch

WORK = "/home/gx/yolo26_prune"
ck = torch.load(f"{WORK}/yolo26s.pt", map_location="cpu", weights_only=False)
tmodel = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
sd = tmodel.state_dict()
mo = onnx.load(f"{WORK}/yolo26s.onnx")
inits_o = {i.name: numpy_helper.to_array(i) for i in mo.graph.initializer}

n_bias_key = sum(1 for k in sd if k.endswith(".conv.bias"))
print(f"state_dict 中 .conv.bias 键数量: {n_bias_key}")

rows = []
for n in mo.graph.node:
    if n.op_type != "Conv":
        continue
    wi = n.input[1]
    if not wi.endswith(".conv.weight") or wi[:-len(".conv.weight")] + ".bn.weight" not in sd:
        continue  # 裸卷积
    tn = wi[:-len(".conv.weight")]
    W_t = sd[f"{tn}.conv.weight"].numpy()
    gam = sd[f"{tn}.bn.weight"].numpy()
    bet = sd[f"{tn}.bn.bias"].numpy()
    mu = sd[f"{tn}.bn.running_mean"].numpy()
    var = sd[f"{tn}.bn.running_var"].numpy()
    sigma = np.sqrt(var + 1e-5)
    s_th = gam / sigma
    W_o = inits_o[n.input[1]]
    num = (W_o * W_t).sum(axis=(1, 2, 3)); den = (W_t * W_t).sum(axis=(1, 2, 3)) + 1e-12
    s_fit = num / den
    # bias 一致性: b_o ?= s_fit*b_t + beta - s_th*mu   (假设折叠用 .pt 统计量)
    b_t = sd[f"{tn}.conv.bias"].numpy() if f"{tn}.conv.bias" in sd else np.zeros(W_t.shape[0])
    b_o = inits_o[n.input[2]].astype(np.float64) if len(n.input) > 2 else None
    if b_o is None:
        rows.append((n.name, np.nan, np.nan, np.nan))
        continue
    b_pred = s_fit * b_t + bet - s_th * mu
    err = np.abs(b_o - b_pred)
    scale = np.abs(b_o).max() + 1e-9
    # 用经验 s_fit 重算 bias 预测: b_o ?= beta_pt - s_fit*mu_pt (b_t=0)
    # 若此误差->0: beta_pt/mu_pt 正确, 只是 sigma_pt != sigma_export(无害);
    # 若仍大: beta_pt/mu_pt 本身错位(致命, 重校准根基错)。
    b_pred2 = bet - s_fit * mu
    err2 = np.abs(b_o - b_pred2).max() / scale
    # 权重尺度一致性
    s_dev = np.abs(s_fit - s_th) / (np.abs(s_th) + 1e-9)
    rows.append((n.name, err.max() / scale, err2, s_dev.max()))

rows.sort(key=lambda r: -(r[1] if r[1] == r[1] else -1))
print(f"{'layer':46s} {'bias err(s_th)':>14s} {'bias err(s_fit)':>16s} {'s rel dev':>10s}")
for name, rel, err2, sd_dev in rows[:14]:
    print(f"{name:46s} {rel:14.3e} {err2:16.3e} {sd_dev:10.3e}")
rels = [r[1] for r in rows if r[1] == r[1]]
sdevs = [r[3] for r in rows if r[3] == r[3]]
err2s = [r[2] for r in rows if r[2] == r[2]]
print(f"\n96 层 bias 相对误差(用 s_th):  median={np.median(rels):.3e}  p90={np.percentile(rels,90):.3e}  max={np.max(rels):.3e}")
print(f"96 层 bias 相对误差(用 s_fit): median={np.median(err2s):.3e}  p90={np.percentile(err2s,90):.3e}  max={np.max(err2s):.3e}")
print(f"96 层 s 相对偏差:             median={np.median(sdevs):.3e}  p90={np.percentile(sdevs,90):.3e}  max={np.max(sdevs):.3e}")