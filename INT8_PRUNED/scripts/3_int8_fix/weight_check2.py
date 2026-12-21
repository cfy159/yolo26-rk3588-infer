# -*- coding: utf-8 -*-
"""INT8 outlier 根因诊断:
1) ONNX 节点普查(Conv/BN/Sigmoid 计数, conv->BN 配对)
2) 3 个 outlier 层: ONNX 原始权重统计 + 后继 BN 统计 + 手工折叠后权重统计
3) .pt state_dict 同层对比(判断 outlier 是训练真实权重还是导出/融合伪影)
4) 全局: |w|>10 的 conv 权重清单 + BN running_var 分布
"""
import numpy as np
import onnx
from onnx import numpy_helper
from collections import Counter

ONNX = "/home/gx/yolo26_prune/yolo26s.onnx"
PT = "/home/gx/yolo26_prune/yolo26s.pt"
OUT = ["model.0.conv.weight", "model.23.cv3.0.1.0.conv.weight", "model.23.cv3.1.1.1.conv.weight"]

m = onnx.load(ONNX)
g = m.graph
inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
census = Counter(n.op_type for n in g.node)
print("=== 1) 节点普查 ===")
print(" ", dict(census))
print("  graph outputs:", [o.name for o in g.output])

out2node = {}
for n in g.node:
    for o in n.output:
        out2node[o] = n

def succ_bn(conv_node):
    for o in conv_node.output:
        nn = out2node.get(o)
        if nn is not None and nn.op_type == "BatchNormalization":
            return nn
    return None

w2node = {}
for n in g.node:
    if n.op_type == "Conv" and len(n.input) > 1 and n.input[1] in inits:
        w2node[n.input[1]] = n

print("\n=== initializer 名样例 ===")
for k in list(inits)[:3]:
    print(" ", k, inits[k].shape)

def stats(a, tag):
    fa = np.abs(a).ravel()
    print(f"  {tag}: shape={a.shape} min={a.min():.4g} max={a.max():.4g} std={a.std():.4g} "
          f"absmean={fa.mean():.4g} absmax={fa.max():.4g} "
          f"n>5:{(fa>5).sum()} n>10:{(fa>10).sum()} n>20:{(fa>20).sum()}")

print("\n=== 2) outlier 层: ONNX 原始权重 / 后继BN / 手工折叠 ===")
for cn in OUT:
    print(f"\n-- {cn} --")
    if cn not in inits:
        frag = cn.split(".conv")[0].split(".")[-2:]
        cand = [k for k in inits if all(f in k for f in frag)][:6]
        print("  未找到该 initializer; 候选:", cand)
        continue
    w = inits[cn]
    stats(w, "raw W ")
    node = w2node.get(cn)
    if node is None:
        print("  未找到对应 Conv 节点")
        continue
    print(f"  conv node.name = {node.name}")
    bn = succ_bn(node)
    if bn is None:
        print("  无后继 BN (裸卷积)")
        continue
    bnw = [numpy_helper.to_array(i) for i in bn.input[1:5]]
    bnn = [i.name for i in bn.input[1:5]]
    for nm, a in zip(bnn, bnw):
        print(f"  BN.{nm}: min={a.min():.6g} max={a.max():.6g} mean={a.mean():.6g}")
    epsv = 1e-5
    for a in bn.attribute:
        if a.name == "epsilon":
            epsv = float(a.f)
    gamma, beta, mean, var = bnw
    s = gamma / np.sqrt(var + epsv)
    wf = w * s.reshape(-1, 1, 1, 1)
    stats(wf, "folded")
    chmax = np.abs(wf).reshape(wf.shape[0], -1).max(1)
    bad = np.argsort(-chmax)[:5]
    print(f"  folded 逐输出通道 absmax top5: {chmax[bad].round(2).tolist()} @ channels {bad.tolist()}")
    chmax0 = np.abs(w).reshape(w.shape[0], -1).max(1)
    print(f"  raw    逐输出通道 absmax top5: {chmax0[np.argsort(-chmax0)[:5]].round(2).tolist()}")

print("\n=== 3) .pt state_dict 对比 ===")
try:
    import torch
    ck = torch.load(PT, map_location="cpu", weights_only=False)
    if hasattr(ck, "state_dict"):
        sd = ck.state_dict()
    elif isinstance(ck, dict) and hasattr(ck.get("model"), "state_dict"):
        sd = ck["model"].state_dict()
    elif isinstance(ck, dict):
        sd = ck.get("model", ck) if isinstance(ck.get("model"), dict) else ck
    else:
        sd = None
    if not isinstance(sd, dict):
        print("  无法解析 .pt, type:", type(ck))
    else:
        print(f"  .pt 解析成功, {len(sd)} 键")
        for cn in OUT:
            if cn in sd:
                stats(sd[cn].detach().cpu().numpy(), f"pt {cn}")
            else:
                print(f"  {cn}: 不在 sd; 候选:", [k for k in sd if cn.split(".conv")[0] in k][:6])
        # 对应 BN 的 running_var
        for cn in OUT:
            base = cn[: cn.rfind(".conv.weight")]
            for suf in (".bn.weight", ".bn.running_var"):
                k = base + suf
                if k in sd:
                    a = sd[k].detach().cpu().numpy()
                    print(f"  pt {k}: min={a.min():.6g} max={a.max():.6g} mean={a.mean():.6g}")
except Exception as e:
    print("  .pt 加载失败:", repr(e))

print("\n=== 4) 全局扫描 ===")
n_big = 0
for i in g.initializer:
    a = numpy_helper.to_array(i)
    if a.ndim == 4 and np.abs(a).max() > 10:
        n_big += 1
        print(f"  |w|>10: {i.name:52s} shape={a.shape} absmax={np.abs(a).max():.1f} absmean={np.abs(a).mean():.3f}")
print(f"  |w|>10 的 4D 权重总数: {n_big}")
bn_vars = []
for n in g.node:
    if n.op_type == "BatchNormalization" and len(n.input) >= 4:
        v = inits.get(n.input[3])
        if v is not None:
            bn_vars.append(float(v.min()))
if bn_vars:
    bv = np.array(bn_vars)
    print(f"  BN 数={len(bv)} running_var(最小值分布): p1={np.percentile(bv,1):.3g} p10={np.percentile(bv,10):.3g} "
          f"median={np.median(bv):.3g} max={bv.max():.3g}")
    print(f"  var_min<1e-3 的 BN 数: {(bv<1e-3).sum()}   <1e-2: {(bv<1e-2).sum()}")