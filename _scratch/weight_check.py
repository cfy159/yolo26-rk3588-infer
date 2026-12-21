# -*- coding: utf-8 -*-
"""检查 ONNX 中 outlier 层的权重分布, 判断离群值是否真实/可裁剪。"""
import numpy as np
import onnx
from onnx import numpy_helper

m = onnx.load("/home/gx/yolo26_prune/yolo26s.onnx")
inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
# 找 conv 节点 -> torch 路径
node2w = {}
for n in m.graph.node:
    if n.op_type != "Conv":
        continue
    wi = n.input[1]
    tn = wi[:-len(".conv.weight")] if wi.endswith(".conv.weight") else wi[:-len(".weight")]
    node2w[tn] = wi

targets = ["/model.0", "/model.23/cv3.0/1/0", "/model.23/cv3.1/1/1/1",
           "/model.23/cv3.0/1", "/model.23/cv3.1/1"]
# 直接按 initializer 名匹配 RKNN 报的 const name (model.X.conv.weight 形式)
for cn in ["model.0.conv.weight", "model.23.cv3.0.1.0.conv.weight", "model.23.cv3.1.1.1.conv.weight"]:
    # RKNN const name 用 . 分隔; ONNX initializer 名可能是 /model.0/conv/Conv_weight 或类似
    pass

# 列出所有含 cv3.0 / cv3.1 / model.0 的 initializer 名
print("=== 相关 initializer 名(样例) ===")
cnt = 0
for name in inits:
    if ("cv3.0" in name or "cv3.1" in name or name.startswith("/model.0/") or "model.0/" in name) and cnt < 20:
        a = inits[name]
        if a.ndim == 4:  # conv weight
            print(f"  {name:55s} shape={a.shape} min={a.min():.3f} max={a.max():.3f} absmean={np.abs(a).mean():.3f} absmax={np.abs(a).max():.3f}")
            cnt += 1

# 重点: 找 weight 绝对值 > 20 的所有 conv 层
print("\n=== 所有 |w|>20 的 conv 权重层 ===")
for n in m.graph.node:
    if n.op_type != "Conv":
        continue
    wi = n.input[1]
    if wi in inits:
        a = inits[wi]
        amax = np.abs(a).max()
        if amax > 20:
            # 找该层 torch 路径
            tn = wi[:-len(".conv.weight")] if wi.endswith(".conv.weight") else wi
            print(f"  {n.name:40s} shape={a.shape} absmax={amax:.1f} absmean={np.abs(a).mean():.3f} std={a.std():.3f}")