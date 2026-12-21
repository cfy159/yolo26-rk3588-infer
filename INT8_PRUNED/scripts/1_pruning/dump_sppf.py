import onnx
m = onnx.load("/home/gx/yolo26_prune/yolo26s.onnx")
for n in m.graph.node:
    parts = n.name.strip("/").split("/")
    if len(parts) >= 2 and parts[0].split(".")[0] == "model" and parts[0].split(".")[1] in ("9", "10"):
        print(n.op_type, "|", n.name, "| in:", list(n.input), "| out:", list(n.output))
        for a in n.attribute:
            if a.name in ("kernel_shape", "strides", "pads", "group", "axis", "perm", "split"):
                print("    attr", a.name, list(a.ints) if a.ints else a.i)