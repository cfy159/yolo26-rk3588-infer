# -*- coding: utf-8 -*-
"""YOLO26s 逐层通道冗余分析（只读原模型）。

对每个 Conv 节点输出张量的每个通道计算两个重要性指标：
  E_c = 校准集上 |激活| 的空间/样本平均 —— 该通道实际携带的信息量（BN 已折叠进权重，故 E 已含 BN 尺度效应）
  U_c = 下游所有路径对该通道的"读取权重"L1 之和（反向传播：Concat/Add/Split/激活等直通节点把下游读取量传回来）
  score_c = (E_c / max E) * (U_c / max U) —— 两者都低 => 冗余通道，优先剪

另统计每层 MACs 占比与"死通道"比例（E < 1% 峰值）。结果写 JSON 供剪枝脚本使用。
"""
import json, traceback
from collections import defaultdict

import numpy as np
import onnx
from onnx import numpy_helper, helper
import onnx.shape_inference as shape_inference
import onnxruntime as ort

WORK = "/home/gx/yolo26_prune"
CALIB = "/home/gx/yolo26_calibration"
OUT_JSON = f"{WORK}/redundancy.json"
REPORT = "/mnt/d/Users/XueLi_G/Desktop/C_work/rk3588_修改/yolo26/_scratch/redundancy_report.txt"

rep = []
def P(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    rep.append(line)

PASSTHROUGH = {"MaxPool", "Resize", "Sigmoid"}

def main():
    import cv2
    m = onnx.load(f"{WORK}/yolo26s.onnx")
    g = m.graph
    inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    conv_nodes = [n for n in g.node if n.op_type == "Conv"]
    P(f"Conv 节点数: {len(conv_nodes)}, 总节点: {len(g.node)}")

    mi = shape_inference.infer_shapes(m)
    shapes = {}
    for vi in list(mi.graph.value_info) + list(mi.graph.input) + list(mi.graph.output):
        dims = [d.dim_value if d.HasField("dim_value") else -1 for d in vi.type.tensor_type.shape.dim]
        shapes[vi.name] = dims

    # ---- MACs（用输出张量的真实空间尺寸）----
    macs = {}
    for n in conv_nodes:
        W = inits[n.input[1]]
        attrs = {a.name: a for a in n.attribute}
        k = list(attrs["kernel_shape"].ints) if "kernel_shape" in attrs else [1, 1]
        grp = attrs["group"].i if "group" in attrs else 1
        os_ = shapes.get(n.output[0], [1, W.shape[0], 1, 1])
        OH, OW = os_[2], os_[3]
        macs[n.name] = int(W.shape[0] * (W.shape[1] // grp) * k[0] * k[1] * OH * OW)
    total_macs = sum(macs.values())
    P(f"全模型 Conv MACs: {total_macs/1e9:.3f} GMac")

    # ---- 扩展图输出 ----
    m2 = onnx.load(f"{WORK}/yolo26s.onnx")
    for n in conv_nodes:
        m2.graph.output.append(helper.ValueInfoProto(name=n.output[0]))
    sess = ort.InferenceSession(m2.SerializeToString(), providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]

    paths = [l.strip() for l in open(f"{CALIB}/datasets.txt") if l.strip()]
    P(f"校准图像: {len(paths)}")
    sum_abs = defaultdict(lambda: None)
    cnt = defaultdict(int)
    for i, p in enumerate(paths):
        img = cv2.imread(p)
        if img is None:
            continue
        x = img.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        outs = sess.run(out_names, {"images": x})
        for name, o in zip(out_names, outs):
            if name == "output0":
                continue
            o = np.asarray(o, dtype=np.float64)
            if o.ndim != 4:
                P(f"  [warn] 非4维输出 {name} shape={o.shape}")
                o = o.reshape(1, o.shape[-2] if o.ndim >= 2 else 1, *o.shape[-2:]) if o.ndim == 3 else o.reshape(1, 1, *o.shape)
                if o.ndim != 4:
                    continue
            c = o.shape[1]
            a = np.abs(o[0]).mean(axis=(1, 2))
            sum_abs[name] = a if sum_abs[name] is None else sum_abs[name] + a
            cnt[name] += 1
        if (i + 1) % 100 == 0:
            P(f"  ...{i+1}/{len(paths)}")

    # ---- 下游使用度 U（先直接读取，再反向传播）----
    # 通道数表 ch_of: 从 Conv 权重 / Concat / Add / Split / 直通算子推
    ch_of = {}
    for n in conv_nodes:
        ch_of[n.output[0]] = inits[n.input[1]].shape[0]
    for n in g.node:
        op = n.op_type
        if op == "Concat":
            ch_of[n.output[0]] = sum(ch_of.get(i, 0) for i in n.input)
        elif op == "Add":
            ch_of[n.output[0]] = ch_of.get(n.input[0], 0) or ch_of.get(n.input[1], 0)
        elif op == "Split":
            sp = None
            for a in n.attribute:
                if a.name == "split" and a.ints:
                    sp = list(a.ints)
            if sp is None and len(n.input) > 1 and n.input[1] in inits:
                sp = [int(v) for v in inits[n.input[1]].reshape(-1)]
            tot = ch_of.get(n.input[0], 0)
            if sp is None:  # axis split 无显式常量: 均分
                sp = [tot // len(n.output)] * len(n.output)
            off = 0
            for j, o in enumerate(n.output):
                ch_of[o] = sp[j]
                off += sp[j]
        elif op in ("MaxPool", "Resize", "Sigmoid", "Mul", "Transpose"):
            ch_of[n.output[0]] = ch_of.get(n.input[0], 0)
    U = {t: np.zeros(c) for t, c in ch_of.items() if c}
    # 直接读取: Conv 消费其输入张量的列权重
    for n in conv_nodes:
        t = n.input[0]
        W = inits[n.input[1]]
        if t in U and U[t].shape[0] == W.shape[1]:
            U[t] += np.abs(W).mean(axis=(0, 2, 3))
    # 反向传播
    for n in reversed(g.node):
        op, o = n.op_type, n.output[0]
        if op == "Concat":
            starts = np.cumsum([0] + [ch_of.get(i, 0) for i in n.input[:-1]])
            for i, inp in enumerate(n.input):
                if inp in U and U[inp].shape[0] == ch_of.get(inp, 0):
                    U[inp] += U[o][int(starts[i]):int(starts[i]) + ch_of.get(inp, 0)]
        elif op == "Add":
            for inp in n.input[:2]:
                if inp in U and U[inp].shape[0] == U[o].shape[0]:
                    U[inp] += U[o]
        elif op == "Split":
            # split 常量
            sp = None
            for a in n.attribute:
                if a.name == "split" and a.ints:
                    sp = list(a.ints)
            if sp is None and n.input[1] in inits:
                sp = list(inits[n.input[1]].reshape(-1).astype(int))
            if sp is not None:
                starts = np.cumsum([0] + sp[:-1])
                for j, outp in enumerate(n.output):
                    if outp in U and n.input[0] in U:
                        U[n.input[0]][int(starts[j]):int(starts[j]) + sp[j]] += U[outp]
        elif op in PASSTHROUGH or op == "Mul":
            for inp in n.input:
                if inp in U and U[inp].shape[0] == U[o].shape[0]:
                    U[inp] += U[o]
        # 其余(Reshape/Slice/MatMul/Softmax/Sub/Div/Transpose)不传播: 头/注意力区域不剪枝

    # ---- 汇总 ----
    layer_info = {}
    P("")
    hdr = f"{'layer':46s} {'out':>4s} {'GMac%':>6s} {'E_med':>8s} {'E_p10':>8s} {'dead%':>5s} {'U_med':>8s}"
    P(hdr)
    for n in conv_nodes:
        t = n.output[0]
        W = inits[n.input[1]]
        O = W.shape[0]
        e = sum_abs[t] / max(cnt[t], 1)
        u = U[t]
        dead = float((e < 0.01 * e.max()).mean()) * 100
        gm = macs[n.name] / total_macs * 100
        P(f"{n.name[:46]:46s} {O:4d} {gm:6.2f} {np.median(e):8.4f} {np.percentile(e,10):8.4f} {dead:5.1f} {np.median(u):8.4f}")
        layer_info[n.name] = {
            "out_channels": int(O),
            "macs": int(macs[n.name]),
            "mac_pct": round(gm, 3),
            "E_per_ch": [round(float(v), 6) for v in e],
            "U_per_ch": [round(float(v), 6) for v in u],
            "dead_pct": round(dead, 2),
        }
    with open(OUT_JSON, "w") as f:
        json.dump({"total_macs": int(total_macs), "layers": layer_info}, f)
    P("")
    P("JSON ->", OUT_JSON)

try:
    main()
except Exception:
    P(traceback.format_exc())
with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(rep))
print("REPORT ->", REPORT)