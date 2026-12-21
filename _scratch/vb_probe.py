# -*- coding: utf-8 -*-
"""VB+probe 手术: 
1) 裁剪分类支 2 个 outlier 权重层 (4σ 左右, 最小函数改动; stem 不裁——per-channel
   权重量化对 per-channel 缩放不变, 且实测 stem 爆炸未伤及 box 通路)。
2) 给分类 sigmoid 的输入 (logits) 加 Identity 节点作为第二图输出 logits_probe,
   用于定位 INT8 塌缩点 (logits 死 => 死在 cv3 支上游; logits 活而分数死 => sigmoid/输出通路)。
输出: yolo26s_vb.onnx; sanity: ORT 对比 box 应不变(裁剪只碰 cv3 权重), 分数应接近原模型。
"""
import json
import numpy as np
import onnx
from onnx import numpy_helper, helper, TensorProto

ONNX = "/home/gx/yolo26_prune/yolo26s.onnx"
OUT = "/home/gx/yolo26_prune/yolo26s_vb.onnx"
CLIP_LAYERS = {
    "model.23.cv3.0.1.0.conv.weight": 4.0,   # std=1.077 -> ~3.7sigma
    "model.23.cv3.1.1.1.conv.weight": 2.0,   # std=0.472 -> ~4.2sigma
}

m = onnx.load(ONNX)
g = m.graph
inits = {i.name: i for i in g.initializer}

print("=== 1) 裁剪 outlier 权重 ===")
for name, T in CLIP_LAYERS.items():
    arr = numpy_helper.to_array(inits[name])
    before = float(np.abs(arr).max())
    new = np.clip(arr, -T, T)
    n_changed = int((new != arr).sum())
    inits[name].CopyFrom(numpy_helper.from_array(new, name))
    print(f"  clip {name}: |w|max {before:.2f} -> {T:.1f}, 改动 {n_changed}/{arr.size} 个权重")

print("=== 2) 加 logits probe 输出 ===")
# 精确链路: output0 的 producer(Concat) -> 其第 2 个输入(分数 Sigmoid 的输出) -> 该 Sigmoid 的输入(logits)
oname = g.output[0].name
concat = None
for n in g.node:
    if oname in n.output:
        concat = n
        break
assert concat is not None and len(concat.input) == 2, f"output0 producer 异常: {concat.name if concat else None}"
out2node = {}
for n in g.node:
    for o in n.output:
        out2node[o] = n
sig_node = out2node.get(concat.input[1])
assert sig_node is not None and sig_node.op_type == "Sigmoid", \
    f"分数来源不是 Sigmoid: {concat.input[1]} -> {sig_node.op_type if sig_node else None}"
logits_name = sig_node.input[0]
print(f"  output0 producer: {concat.name} inputs={list(concat.input)}")
print(f"  分类 Sigmoid: {sig_node.name}, logits 张量: {logits_name}")

g.node.append(helper.make_node("Identity", [logits_name], ["logits_probe"], name="probe_logits_identity"))
g.output.append(helper.make_tensor_value_info("logits_probe", TensorProto.FLOAT, [1, 80, 8400]))
print("  graph outputs:", [o.name for o in g.output])

onnx.checker.check_model(m)
onnx.save(m, OUT)
print("saved:", OUT)

print("=== 3) ORT sanity ===")
import cv2
import onnxruntime as ort
so = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
sv = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])

def letterbox_np(img_bgr, size=640, pad=114):
    h, w = img_bgr.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), pad, dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

def decode_scores(out0, conf=0.25):
    p = out0[0].T
    sc = p[:, 4:]
    cid = sc.argmax(1)
    cf = sc[np.arange(len(cid)), cid]
    return int((cf >= conf).sum()), float(cf.max())

paths = json.load(open("/home/gx/yolo26_calibration/manifest.json"))["val"][:3]
for p in paths:
    img = cv2.imread(p)
    img_rgb = letterbox_np(img)
    x = img_rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    o0 = so.run(None, {"images": x})[0]
    r1 = sv.run(None, {"images": x})
    o1, lp = r1[0], r1[1]
    box_diff = float(np.abs(o1[0, :4] - o0[0, :4]).max())
    sc_diff = float(np.abs(o1[0, 4:] - o0[0, 4:]).max())
    n0, m0 = decode_scores(o0)
    n1, m1 = decode_scores(o1)
    name = p.split("/")[-1]
    print(f"  {name}: box_maxdiff={box_diff:.2e} score_maxdiff={sc_diff:.4f} "
          f"det@0.25 原={n0} 剪={n1} max分 原={m0:.4f} 剪={m1:.4f} "
          f"logits范围=[{lp.min():.2f},{lp.max():.2f}]")
print("VB_SANITY: OK")
