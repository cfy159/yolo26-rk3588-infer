# -*- coding: utf-8 -*-
"""YOLO26s 剪枝模型 -> RKNN INT8 (rk3588) 转换 + 模拟器端到端验证。

量化配置沿用用户既有转换范式 (/home/gx/yolo11_convert_new/convert.py):
  quantized_algorithm='normal'(仿射对称量化, 权重按通道), quantized_method='channel',
  dataset=/home/gx/yolo26_calibration/datasets.txt (301 张: 用户 52 张暗光工作台图 + bus.jpg,
  每张 7 种增广 letterbox640), target_platform='rk3588', rknn_batch_size=1。
输入约定: 运行时喂 uint8 RGB NHWC (letterbox 640 / pad 114),
config mean=0/std=255 与 ONNX 侧 float NCHW /255 等价 (可行性测试 cosine=0.999999)。
"""
import json, os, shutil, time, traceback
import numpy as np

WORK = "/home/gx/yolo26_prune"
CALIB = "/home/gx/yolo26_calibration"
# 可配置: ONNX_IN=输入 onnx 路径; OUT_NAME=输出模型基名(默认 yolo26s_int8). 便于转剪枝版或未剪枝版.
PRUNED_ONNX = os.environ.get("ONNX_IN", f"{WORK}/yolo26s.onnx")
OUT_NAME = os.environ.get("OUT_NAME", "yolo26s_int8")
OUT_DIR = "/mnt/d/Users/XueLi_G/Desktop/C_work/rk3588_修改/yolo26/INT8_PRUNED"
OUT_MODEL_DIR = f"{OUT_DIR}/{OUT_NAME}_rknn_model"
OUT_RKNN = f"{OUT_MODEL_DIR}/{OUT_NAME}-rk3588.rknn"
META_SRC = "/mnt/d/Users/XueLi_G/Desktop/C_work/rk3588_修改/yolo26/FP16/yolo26s_rknn_model/metadata.yaml"
LOG = os.environ.get("LOG_PATH", "/mnt/d/Users/XueLi_G/Desktop/C_work/rk3588_修改/yolo26/_scratch/convert_int8.txt")

log_f = open(LOG, "w", encoding="utf-8")
def P(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    log_f.write(line + "\n"); log_f.flush()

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

def nms_simple(boxes, scores, iou):
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        order = order[1:]
        if not len(order):
            break
        x1 = np.maximum(boxes[i, 0], boxes[order, 0]); x2 = np.minimum(boxes[i, 2], boxes[order, 2])
        y1 = np.maximum(boxes[i, 1], boxes[order, 1]); y2 = np.minimum(boxes[i, 3], boxes[order, 3])
        inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        ai = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        aj = (boxes[order, 2] - boxes[order, 0]) * (boxes[order, 3] - boxes[order, 1])
        iou_v = inter / (ai + aj - inter + 1e-9)
        order = order[iou_v <= iou]
    return np.asarray(keep, dtype=int)

def decode(out0, conf=0.25, iou=0.7, maxdet=300):
    p = out0[0].T
    boxes_wh = p[:, :4]; sc = p[:, 4:]
    cid = sc.argmax(1); confs = sc[np.arange(len(cid)), cid]
    m = confs >= conf
    boxes_wh, confs, cid = boxes_wh[m], confs[m], cid[m]
    if not len(confs):
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)
    cx, cy, w, h = boxes_wh.T
    bb = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    o = np.argsort(-confs)[:maxdet]
    bb, confs, cid = bb[o], confs[o], cid[o]
    k = nms_simple(bb, confs, iou)
    return bb[k], confs[k], cid[k]

t_start = time.time()
try:
    import cv2
    from rknn.api import RKNN

    os.makedirs(OUT_MODEL_DIR, exist_ok=True)

    P("step1: rknn config + load_onnx(剪枝模型)")
    rknn = RKNN(verbose=False)
    QUANT_ALGO = os.environ.get("QUANT_ALGO", "normal")
    ret = rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        quantized_algorithm=QUANT_ALGO,
        quantized_method="channel",
        target_platform="rk3588",
    )
    P("  config ret =", ret, f"quantized_algorithm={QUANT_ALGO}")
    ret = rknn.load_onnx(model=PRUNED_ONNX)
    P("  load_onnx ret =", ret)
    if ret != 0:
        raise RuntimeError("load_onnx failed")

    P("step2: build INT8 (do_quantization=True, dataset=301 张校准图) ...")
    t0 = time.time()
    ret = rknn.build(do_quantization=True, dataset=f"{CALIB}/datasets.txt", rknn_batch_size=1)
    P("  build ret =", ret, f"({time.time()-t0:.1f}s)")
    if ret != 0:
        raise RuntimeError("build failed")

    P("step3: export_rknn")
    t0 = time.time()
    ret = rknn.export_rknn(OUT_RKNN)
    P("  export ret =", ret, f"({time.time()-t0:.1f}s)  -> {OUT_RKNN}")
    if ret != 0:
        raise RuntimeError("export failed")

    P("step4: metadata.yaml (复制 FP16 版, quantize 16->8)")
    meta = open(META_SRC, encoding="utf-8").read()
    meta = meta.replace("quantize: 16", "quantize: 8")
    open(f"{OUT_MODEL_DIR}/metadata.yaml", "w", encoding="utf-8").write(meta)
    P("  ->", f"{OUT_MODEL_DIR}/metadata.yaml")

    P("step5: init_runtime(模拟器) + 验证集端到端对比 (INT8 rknn vs 剪枝 ONNX)")
    ret = rknn.init_runtime()
    P("  init_runtime ret =", ret)
    import onnxruntime as ort
    sess = ort.InferenceSession(PRUNED_ONNX, providers=["CPUExecutionProvider"])
    val_paths = json.load(open(f"{CALIB}/manifest.json"))["val"]
    cos = []; corr = []; det_r = []; det_o = []; matched = 0; tot = 0
    maxr = []; maxo = []; det_r05 = []; det_o05 = []; const_r = 0
    box_mae = []; box_max = []
    SCALE640 = os.environ.get("SCALE640", "0") == "1"
    PROBE = os.environ.get("PROBE", "0") == "1"
    pl_min_rk = []; pl_max_rk = []; pl_min_on = []; pl_max_on = []; pl_dead_rk = []
    SPLIT = os.environ.get("SPLIT", "0") == "1"
    sp_rk = []; sp_on = []; box_raw_mae = []
    n_bad = 0
    for pth in val_paths:
        img = cv2.imread(pth)
        if img is None:
            continue
        img_rgb, _, _, _ = letterbox_np(img, 640)
        outs = rknn.inference(inputs=[img_rgb[None].astype(np.uint8)])
        x = img_rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        res = sess.run(None, {"images": x})
        if SPLIT:
            rk_box = np.asarray(outs[0], dtype=np.float32)
            rk_logits = np.asarray(outs[1], dtype=np.float32)
            rk_out = np.concatenate([rk_box, 1.0 / (1.0 + np.exp(-rk_logits))], axis=1)
            on_box = np.asarray(res[0], dtype=np.float32)
            on_logits = np.asarray(res[1], dtype=np.float32)
            on_out = np.concatenate([on_box, 1.0 / (1.0 + np.exp(-on_logits))], axis=1)
            if len(outs) > 2 and len(res) > 2:
                sp_rk.append(float(np.asarray(outs[2], dtype=np.float32)[0].max()))
                sp_on.append(float(np.asarray(res[2], dtype=np.float32)[0].max()))
                box_raw_mae.append(float(np.abs(rk_box - on_box).mean()))
        else:
            rk_out = np.asarray(outs[0], dtype=np.float32)
            on_out = res[0]
        if PROBE and len(outs) > 1 and len(res) > 1:
            rk_lp = np.asarray(outs[1], dtype=np.float32)
            on_lp = np.asarray(res[1], dtype=np.float32)
            pl_min_rk.append(float(rk_lp.min())); pl_max_rk.append(float(rk_lp.max()))
            pl_min_on.append(float(on_lp.min())); pl_max_on.append(float(on_lp.max()))
            pl_dead_rk.append(float((rk_lp < -15.0).mean()))
        if rk_out.shape != on_out.shape:
            n_bad += 1
            continue
        if SCALE640:
            rk_out = rk_out.copy(); rk_out[0, 4:, :] /= 640.0
            on_out = on_out.copy(); on_out[0, 4:, :] /= 640.0
        box_mae.append(float(np.abs(rk_out[0, :4] - on_out[0, :4]).mean()))
        box_max.append(float(np.abs(rk_out[0, :4] - on_out[0, :4]).max()))
        a, b = rk_out.reshape(-1), on_out.reshape(-1)
        cos.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
        rs, os_ = rk_out[0, 4:], on_out[0, 4:]
        corr.append(float(np.corrcoef(rs.reshape(-1), os_.reshape(-1))[0, 1]))
        maxr.append(float(rs.max())); maxo.append(float(os_.max()))
        if float(rs.std()) < 1e-6:
            const_r += 1
        br, cr, lr = decode(rk_out, 0.25)
        bo, co, lo = decode(on_out, 0.25)
        det_r.append(len(br)); det_o.append(len(bo))
        _, cr05, _ = decode(rk_out, 0.05); _, co05, _ = decode(on_out, 0.05)
        det_r05.append(len(cr05)); det_o05.append(len(co05))
        tot += len(bo)
        for i in range(len(bo)):
            best = -1.0
            for j in range(len(br)):
                if lr[j] != lo[i]:
                    continue
                x1 = max(bo[i, 0], br[j, 0]); x2 = min(bo[i, 2], br[j, 2])
                y1 = max(bo[i, 1], br[j, 1]); y2 = min(bo[i, 3], br[j, 3])
                inter = max(0, x2 - x1) * max(0, y2 - y1)
                ai = (bo[i, 2] - bo[i, 0]) * (bo[i, 3] - bo[i, 1])
                aj = (br[j, 2] - br[j, 0]) * (br[j, 3] - br[j, 1])
                iou_v = inter / (ai + aj - inter + 1e-9)
                if iou_v > best:
                    best = iou_v
            if best >= 0.5:
                matched += 1
    P(f"  对比 {len(cos)} 张: output0 cosine mean={np.mean(cos):.6f} min={np.min(cos):.6f}")
    P(f"  分类分数 corr mean={np.mean(corr):.6f}")
    P(f"  检测数(conf0.25) mean: rknn={np.mean(det_r):.2f} onnx={np.mean(det_o):.2f}; "
      f"IoU>=0.5 匹配率={matched}/{tot}={matched/max(tot,1)*100:.1f}%")
    P(f"  检测数(conf0.05) mean: rknn={np.mean(det_r05):.2f} onnx={np.mean(det_o05):.2f}")
    P(f"  max分类分数 mean: rknn={np.mean(maxr):.4f} onnx={np.mean(maxo):.4f}; "
      f"rknn范围=[{min(maxr):.4f},{max(maxr):.4f}]")
    P(f"  分类分数恒定(塌缩)图数: {const_r}/{len(cos)}")
    P(f"  box通道误差: MAE={np.mean(box_mae):.4f}px max={np.max(box_max):.4f}px")
    P(f"  形状异常 {n_bad} 张")
    if PROBE and pl_min_rk:
        P(f"  logits_probe rknn: 每图min均值={np.mean(pl_min_rk):.2f} max均值={np.mean(pl_max_rk):.2f} "
          f"logits<-15占比均值={np.mean(pl_dead_rk)*100:.2f}%")
        P(f"  logits_probe onnx: 每图min均值={np.mean(pl_min_on):.2f} max均值={np.mean(pl_max_on):.2f}")
    if SPLIT and sp_rk:
        P(f"  sigmoid_probe max: rknn均值={np.mean(sp_rk):.4f} onnx均值={np.mean(sp_on):.4f}")
        P(f"  box原始张量MAE(split直比)={np.mean(box_raw_mae):.4f}px")
    P("CONVERT_INT8: OK")
except Exception:
    P("CONVERT_INT8 FAILED:")
    P(traceback.format_exc())
finally:
    P(f"total {time.time()-t_start:.1f}s")
    log_f.close()
