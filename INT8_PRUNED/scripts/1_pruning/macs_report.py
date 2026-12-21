# -*- coding: utf-8 -*-
"""统计剪枝后 MAC 缩减: 原 ONNX 每层 Conv MACs(由 redundancy.json) × 通道保留比。"""
import json, sys
import onnx

WORK = "/home/gx/yolo26_prune"
SUF = sys.argv[1] if len(sys.argv) > 1 else ""
red = json.load(open(f"{WORK}/redundancy.json"))
summ = json.load(open(f"{WORK}/prune_summary{SUF}.json"))
keep = summ["keep_info"]
mo = onnx.load(f"{WORK}/yolo26s.onnx")
shape = {}
for n in mo.graph.node:
    if n.op_type != "Conv":
        continue
    W = None
    for i in mo.graph.initializer:
        if i.name == n.input[1]:
            W = i
            break
    from onnx import numpy_helper
    a = numpy_helper.to_array(W)
    shape[n.name] = a.shape  # [O, I/grp, kh, kw]

tot_o = red["total_macs"]
tot_p = 0.0
rows = []
for name, li in red["layers"].items():
    macs = li["macs"]
    if name in keep:
        ki = keep[name]
        O, K_O = li["out_channels"], ki["kept"]
        # 原始输入通道 I = W.shape[1]*grp; 保留 in_kept = ki["in_kept"]
        s = shape[name]
        I = s[1]  # 进 keep_info 的均为 grp=1 层(分组卷积输入被剪会触发断言), I 即总输入通道
        ratio = (K_O / O) * (ki["in_kept"] / I)
        macs_p = macs * ratio
    else:
        macs_p = macs
    tot_p += macs_p
    rows.append((macs - macs_p, name, macs, macs_p))
rows.sort(reverse=True)
print(f"原模型总 MACs = {tot_o/1e9:.3f} G")
print(f"剪枝后总 MACs = {tot_p/1e9:.3f} G  (缩减 {(1-tot_p/tot_o)*100:.1f}%)")
print("MAC 节省 top10:")
for d, name, m0, m1 in rows[:10]:
    print(f"  {name:48s} {m0/1e6:8.1f}M -> {m1/1e6:8.1f}M  (省 {d/1e6:.1f}M)")