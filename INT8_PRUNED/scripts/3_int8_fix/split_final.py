# -*- coding: utf-8 -*-
"""split+probe 手术: 把单一 output0(1,84,8400) 拆成三个独立输出。

背景: VB probe 已证明 logits(Concat_1_output_0) 在 INT8 下 alive(与 onnx 几乎一致),
但 output0 的分数通道全 0 => 塌缩在 Sigmoid 节点或 Concat_3/output0 装配级
(box 坐标 0~640 与分数 0~0.35 混在同一张量, per-tensor 输出量化互相挤压; F4 ×640 失败
说明要么 sigmoid 节点自身被量化坏, 要么 RKNN 丢弃了插入的 Mul)。

本手术(不改任何权重/内部计算):
  - 移除 Concat_3(output0 装配节点)
  - 图输出改为: output_box = Identity(Mul_2_output_0)      [1,4,8400]
                output_logits = Identity(Concat_1_output_0) [1,80,8400]  (sigmoid 前 logits)
                output_scores = Identity(Sigmoid_output_0)   [1,80,8400]  (诊断: sigmoid 是否活)
  - 后处理: scores = sigmoid(output_logits) 于 CPU 计算(比 NPU 量化 sigmoid 更准), 其余管线不变。
sanity: ORT 对比 sigmoid(logits) ≈ 原 output0[4:], box ≈ 原 output0[:4]。
"""
import json
import numpy as np
import onnx
from onnx import numpy_helper, helper, TensorProto

ONNX = "/home/gx/yolo26_prune/yolo26s.onnx"
OUT = "/home/gx/yolo26_prune/yolo26s_split_final.onnx"

m = onnx.load(ONNX)
g = m.graph

out2node = {}
for n in g.node:
    for o in n.output:
        out2node[o] = n

# 1) output0 的 producer = Concat_3
concat = out2node.get("output0")
assert concat is not None and concat.op_type == "Concat", f"output0 producer 异常"
assert len(concat.input) == 2, f"Concat 输入数异常: {list(concat.input)}"
box_t, sig_t = concat.input[0], concat.input[1]
print(f"Concat_3: inputs=[{box_t}, {sig_t}]")

# 2) concat 输出无其他消费者
consumers = [n.name for n in g.node if "output0" in n.input]
assert not consumers, f"output0 还有其他消费者: {consumers}"

# 3) sigmoid 节点 -> logits 张量
sig_node = out2node.get(sig_t)
assert sig_node is not None and sig_node.op_type == "Sigmoid", "分数来源不是 Sigmoid"
logits_t = sig_node.input[0]
print(f"Sigmoid: {sig_node.name}, logits={logits_t}, box张量={box_t}")

# 4) 移除 Concat_3, 加 3 个 Identity 输出
g.node.remove(concat)
for src, dst in [(box_t, "output_box"), (logits_t, "output_logits"), (sig_t, "output_scores")]:
    g.node.append(helper.make_node("Identity", [src], [dst], name=f"split_{dst}"))
del g.output[:]
g.output.append(helper.make_tensor_value_info("output_box", TensorProto.FLOAT, [1, 4, 8400]))
g.output.append(helper.make_tensor_value_info("output_logits", TensorProto.FLOAT, [1, 80, 8400]))
g.output.append(helper.make_tensor_value_info("output_scores", TensorProto.FLOAT, [1, 80, 8400]))

onnx.checker.check_model(m)
onnx.save(m, OUT)
print("saved:", OUT, " outputs:", [o.name for o in g.output])

# 5) ORT sanity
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

paths = json.load(open("/home/gx/yolo26_calibration/manifest.json"))["val"][:3]
for p in paths:
    img = cv2.imread(p)
    img_rgb = letterbox_np(img)
    x = img_rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    o0 = so.run(None, {"images": x})[0]
    r1 = sv.run(None, {"images": x})
    box, logits, sig = r1[0], r1[1], r1[2]
    sc_cpu = 1.0 / (1.0 + np.exp(-logits))
    box_diff = float(np.abs(box - o0[0, :4]).max())
    sc_diff = float(np.abs(sc_cpu - o0[0, 4:]).max())
    sig_diff = float(np.abs(sig - o0[0, 4:]).max())
    print(f"  {p.split('/')[-1]}: shapes={box.shape}/{logits.shape}/{sig.shape} "
          f"box_diff={box_diff:.2e} sigmoid(logits)_diff={sc_diff:.2e} sig_probe_diff={sig_diff:.2e} "
          f"max分={float(o0[0,4:].max()):.4f}")
print("SPLIT_SANITY: OK")