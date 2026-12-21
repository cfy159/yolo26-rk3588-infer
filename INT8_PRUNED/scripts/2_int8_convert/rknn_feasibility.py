# -*- coding: utf-8 -*-
"""可行性测试：rknn-toolkit2 2.0.0b0 转换 yolo26s.onnx (FP16) + 模拟器推理对比 ONNX Runtime。只读模型文件。"""
import sys, time, traceback
import numpy as np

LOG = "/mnt/d/Users/XueLi_G/Desktop/C_work/rk3588_修改/yolo26/_scratch/rknn_feasibility.txt"
log_f = open(LOG, "w", encoding="utf-8")
def P(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    log_f.write(line + "\n"); log_f.flush()

WORK = "/home/gx/yolo26_prune"

def letterbox_np(img_bgr, size=640, pad=114):
    import cv2
    h, w = img_bgr.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), pad, dtype=np.uint8)
    top = (size - nh) // 2; left = (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), r, left, top

t_start = time.time()
try:
    import cv2
    from rknn.api import RKNN

    P("step1: 加载图像", f"{WORK}/bus.jpg")
    img = cv2.imread(f"{WORK}/bus.jpg")
    assert img is not None
    img_rgb, ratio, px, py = letterbox_np(img, 640)

    P("step2: rknn config + load_onnx")
    rknn = RKNN(verbose=False)
    ret = rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform="rk3588",
    )
    P("  config ret =", ret)
    ret = rknn.load_onnx(model=f"{WORK}/yolo26s.onnx")
    P("  load_onnx ret =", ret)
    if ret != 0:
        raise RuntimeError("load_onnx failed")

    P("step3: build FP16 (do_quantization=False) ...")
    t0 = time.time()
    ret = rknn.build(do_quantization=False, rknn_batch_size=1)
    P("  build ret =", ret, f"({time.time()-t0:.1f}s)")
    if ret != 0:
        raise RuntimeError("build failed")

    P("step4: export_rknn")
    ret = rknn.export_rknn(f"{WORK}/yolo26s_fp16_test.rknn")
    P("  export ret =", ret)
    if ret != 0:
        raise RuntimeError("export failed")

    P("step5: init_runtime (模拟器) + 推理")
    ret = rknn.init_runtime()
    P("  init_runtime ret =", ret)
    t0 = time.time()
    outputs = rknn.inference(inputs=[img_rgb[None].astype(np.uint8)])
    P(f"  inference ok ({time.time()-t0:.1f}s)")
    for o in outputs:
        P("  out:", o.shape, o.dtype, "min=%.4f max=%.4f" % (o.min(), o.max()))
    rknn_out = np.asarray(outputs[0], dtype=np.float32)
    np.save(f"{WORK}/rknn_sim_output.npy", rknn_out)

    P("step6: ONNX Runtime 对比")
    import onnxruntime as ort
    sess = ort.InferenceSession(f"{WORK}/yolo26s.onnx", providers=["CPUExecutionProvider"])
    x = img_rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    t0 = time.time()
    onnx_out = sess.run(None, {"images": x})[0]
    P(f"  onnxruntime ok ({time.time()-t0:.1f}s)", onnx_out.shape, onnx_out.dtype)
    np.save(f"{WORK}/onnx_output.npy", onnx_out)

    P("step7: 数值对比 (rknn模拟器 vs onnxruntime)")
    P("  rknn shape:", rknn_out.shape, "onnx shape:", onnx_out.shape)
    if rknn_out.shape == onnx_out.shape:
        a, b = rknn_out.reshape(-1), onnx_out.reshape(-1)
        diff = np.abs(a - b)
        P("  max_abs_diff=%.6f mean_abs_diff=%.6f" % (diff.max(), diff.mean()))
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        P("  cosine=%.6f" % cos)
        # 分数通道对比（后 80 通道）
        rs, os_ = rknn_out[0, 4:], onnx_out[0, 4:]
        P("  cls scores: rknn max=%.4f onnx max=%.4f  corr=%.6f" % (rs.max(), os_.max(), np.corrcoef(rs.reshape(-1), os_.reshape(-1))[0,1]))
        rb, ob = rknn_out[0, :4], onnx_out[0, :4]
        P("  box channels: max|diff|=%.4f (box scale=640px)" % np.abs(rb - ob).max())
    P("FEASIBILITY: OK")
except Exception:
    P("FEASIBILITY FAILED:")
    P(traceback.format_exc())
finally:
    P(f"total {time.time()-t_start:.1f}s")
    log_f.close()