# -*- coding: utf-8 -*-
"""F4'': 在 output0 前对分类分数通道 ×640 (数学精确等价, 只改数值范围).

机理假设: RKNN INT8 对单一输出张量 output0(1,84,8400) 做 per-tensor 量化,
box 坐标通道(0~640)主导 scale(~2.5), 分类分数通道(0~0.4)全被量化到 0
(实测: 分数全 0.0000、任何 conf 阈值 0 检测、box cosine 高、normal/kl 同塌、FP16 正常)。
修复: 插入 Mul(mult[1,84,1]) (前 4 行 ×1, 后 80 行 ×640), 分类分数与 box 坐标
同落 0~640 范围 → per-tensor scale 不再压死分数。后处理只需 output0[:,4:] /= 640。

sanity: ORT 对比 variant vs 原模型 (box 应完全一致, 分数应精确 ×640)。
"""
import json
import numpy as np
import onnx
from onnx import helper, TensorProto

ONNX = "/home/gx/yolo26_prune/yolo26s.onnx"
OUT = "/home/gx/yolo26_prune/yolo26s_f4.onnx"
SCALE = 640.0

m = onnx.load(ONNX)
g = m.graph
oname = g.output[0].name
shape_decl = [d.dim_value if d.HasField("dim_value") else d.dim_param for d in g.output[0].type.tensor_type.shape.dim]
print(f"graph output: {oname} shape={shape_decl}")

pos = None
prod = None
for i, n in enumerate(g.node):
    if oname in n.output:
        prod = n
        pos = i
        break
assert prod is not None, "producer not found"
print(f"producer: op={prod.op_type} name={prod.name} inputs={list(prod.input)} outputs={list(prod.output)}")
assert len(prod.output) == 1, "producer 多输出, 需换策略"

# 检查是否有其他节点消费 oname (若有则改名会破坏语义)
consumers = [n.name for n in g.node if oname in n.input]
print("oname 的其他消费者:", consumers if consumers else "无")

tmp_name = "f4_pre_scale_tmp"
# 1) producer 输出改名
outs = list(prod.output)
outs[0] = tmp_name
del prod.output[:]
prod.output.extend(outs)

# 2) 乘子初始化器 [1,84,1]: 行0-3=1, 行4-83=640
mult = np.ones((1, 84, 1), dtype=np.float32)
mult[0, 4:, :] = SCALE
init_name = "f4_score_scale"
g.initializer.append(helper.make_tensor(init_name, TensorProto.FLOAT, [1, 84, 1], mult.reshape(-1).tolist()))

# 3) Mul 节点插到 producer 之后
mul_node = helper.make_node("Mul", [tmp_name, init_name], [oname], name="f4_scale_scores")
nodes = list(g.node)
nodes.insert(pos + 1, mul_node)
del g.node[:]
g.node.extend(nodes)

onnx.checker.check_model(m)
onnx.save(m, OUT)  # onnx 1.14: onnx.save(model, path)
print("saved:", OUT)

# ---- sanity: ORT 对比 ----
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

paths = json.load(open("/home/gx/yolo26_calibration/manifest.json"))["val"][:2]
for p in paths:
    img = cv2.imread(p)
    img_rgb = letterbox_np(img)
    x = img_rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    o0 = so.run(None, {"images": x})[0]
    o1 = sv.run(None, {"images": x})[0]
    box_diff = float(np.abs(o1[0, :4] - o0[0, :4]).max())
    sc_x640_diff = float(np.abs(o1[0, 4:] - SCALE * o0[0, 4:]).max())
    print(f"{p.split('/')[-1]}: shape={o1.shape} box_maxdiff={box_diff:.3e} "
          f"score×640_maxdiff={sc_x640_diff:.3e} score范围=[{o1[0,4:].min():.2f},{o1[0,4:].max():.2f}]")
print("F4_SANITY: OK")