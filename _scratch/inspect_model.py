# -*- coding: utf-8 -*-
"""检查 yolo26s.onnx / yolo26s.pt 的结构，输出报告。只读分析。"""
import sys, json, traceback
from collections import Counter

REPORT = "/mnt/d/Users/XueLi_G/Desktop/C_work/rk3588_修改/yolo26/_scratch/model_report.txt"
out = []
def P(*a):
    line = " ".join(str(x) for x in a)
    out.append(line)
    print(line)

def section(title):
    P("")
    P("=" * 70)
    P(title)
    P("=" * 70)

# ---------------------------------------------------------------- ONNX
section("ONNX 模型概览 (yolo26s.onnx)")
try:
    import onnx
    from onnx import numpy_helper, helper
    m = onnx.load("yolo26s.onnx", load_external_data=False)
    g = m.graph
    P("ir_version:", m.ir_version)
    P("opset:", [(o.domain, o.version) for o in m.opset_import])
    P("producer:", m.producer_name, m.producer_version)
    P("doc_string:", (m.doc_string or "")[:200])

    def shape_of(vi):
        dims = []
        for d in vi.type.tensor_type.shape.dim:
            if d.HasField("dim_value"):
                dims.append(d.dim_value)
            elif d.HasField("dim_param"):
                dims.append(d.dim_param)
            else:
                dims.append("?")
        return dims, vi.type.tensor_type.elem_type

    P("\n-- inputs --")
    for vi in g.input:
        P(" ", vi.name, shape_of(vi))
    P("-- outputs --")
    for vi in g.output:
        P(" ", vi.name, shape_of(vi))

    ops = Counter(n.op_type for n in g.node)
    P("\n-- 节点类型统计 --")
    for k, v in ops.most_common():
        P(f"  {k:22s} {v}")
    P("  total nodes:", len(g.node))

    init_shapes = {i.name: list(i.dims) for i in g.initializer}
    big = [(k, v) for k, v in init_shapes.items() if any((d or 0) > 512 for d in v)]
    P("\n-- 大 initializer (任一维>512) --")
    for k, v in sorted(big, key=lambda x: -int(__import__('math').prod([d or 1 for d in x[1]]))):
        P(f"  {k:40s} {v}")

    # 归一化检查：输入附近是否有 Div/Mul(255) 等
    section("ONNX 输入端前 12 个节点（检查是否内置 /255 归一化）")
    for n in g.node[:12]:
        attrs = {a.name: (a.i if a.type == a.INTS and len(a.ints) == 1 else (list(a.ints) if a.ints else (a.f if a.type == a.FLOAT else (a.s.decode() if a.type == a.STRING else a.i)))) for a in n.attribute}
        P(f"  {n.op_type:18s} in={list(n.input)} out={list(n.output)} attrs={attrs}")

    section("所有 Conv / BatchNormalization 节点")
    conv_idx = 0
    for i, n in enumerate(g.node):
        if n.op_type == "Conv":
            conv_idx += 1
            attrs = {a.name: (list(a.ints) if a.ints else (a.f if a.type == a.FLOAT else a.i)) for a in n.attribute}
            wshape = init_shapes.get(n.input[1], "?")
            bshape = init_shapes.get(n.input[2], "?") if len(n.input) > 2 else None
            P(f"  conv#{conv_idx:03d} node={n.name[:36]:36s} w={str(wshape):18s} b={str(bshape):10s} k={attrs.get('kernel_shape')} s={attrs.get('strides')} p={attrs.get('pads')} g={attrs.get('groups',1)} in={n.input[0]} out={n.output[0]}")
        elif n.op_type == "BatchNormalization":
            P(f"  BN    node={n.name[:36]:36s} in={n.input[0]} out={n.output[0]}")

    section("ONNX 最后 55 个节点（检测头区域）")
    for n in g.node[-55:]:
        attrs = {a.name: (list(a.ints) if a.ints else (round(a.f,4) if a.type == a.FLOAT else a.i)) for a in n.attribute}
        P(f"  {n.op_type:18s} name={n.name[:40]:40s} in={list(n.input)} out={list(n.output)} attrs={attrs if attrs else ''}")
except Exception:
    P("ONNX 检查失败:")
    P(traceback.format_exc())

# ---------------------------------------------------------------- Torch
section("Torch 模型 (yolo26s.pt) 结构")
try:
    from ultralytics import YOLO
    model = YOLO("yolo26s.pt")
    P("task:", model.task, "| model type:", type(model.model).__name__)
    try:
        y = model.model.yaml
        P("\n-- model.yaml --")
        P(json.dumps(y, indent=1, ensure_ascii=False, default=str))
    except Exception:
        P("no yaml attr")
        traceback.print_exc()

    P("\n-- 模块树 (named_modules, 仅含参数模块) --")
    import torch.nn as nn
    n_params = 0
    for name, mod in model.model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.BatchNorm2d)):
            np_ = sum(p.numel() for p in mod.parameters(recurse=False))
            n_params += np_
            extra = ""
            if isinstance(mod, nn.Conv2d):
                extra = f"k={mod.kernel_size} s={mod.stride} p={mod.padding} g={mod.groups} bias={mod.bias is not None}"
            P(f"  {name:44s} {type(mod).__name__:16s} in={mod.in_channels:5d} out={mod.out_channels:5d} params={np_:8d} {extra}")
    P("  参数合计(Conv+BN):", n_params)
    tot = sum(p.numel() for p in model.model.parameters())
    P("  全模型参数:", tot)

    P("\n-- 顶层 Sequential 子层 --")
    for i, layer in enumerate(model.model.model):
        last = None
        for n_, m_ in layer.named_modules():
            if isinstance(m_, nn.Conv2d):
                last = (n_, m_.in_channels, m_.out_channels)
        P(f"  [{i:2d}] {type(layer).__name__:20s} {getattr(layer,'f',None)} last_conv={last}")
except Exception:
    P("Torch 检查失败:")
    P(traceback.format_exc())

section("ultralytics / 环境版本")
try:
    import ultralytics, torch, onnxruntime, numpy
    P("ultralytics:", ultralytics.__version__)
    P("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
    P("onnxruntime:", onnxruntime.__version__)
    P("numpy:", numpy.__version__)
    import rknn
    P("rknn api ok")
except Exception:
    P(traceback.format_exc())

with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("\nREPORT WRITTEN:", REPORT)