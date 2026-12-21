# -*- coding: utf-8 -*-
"""诊断 INT8 rknn vs ONNX 分类分数: 是压垮(全<阈值)还是轻微偏移.
对若干验证图, 输出每图 max 分类分数(rknn/onnx) + 各阈值检测数 + 分数分布统计。
"""
import json, sys
import numpy as np
import cv2

WORK = "/home/gx/yolo26_prune"
CALIB = "/home/gx/yolo26_calibration"
RKNN_PATH = "/mnt/d/Users/XueLi_G/Desktop/C_work/rk3588_修改/yolo26/INT8_PRUNED/yolo26s_int8_rknn_model/yolo26s_int8-rk3588.rknn"
ONNX = f"{WORK}/yolo26s.onnx"

def letterbox_np(img_bgr, size=640, pad=114):
    h, w = img_bgr.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), pad, dtype=np.uint8)
    top = (size - nh) // 2; left = (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), r, left, top

def nms_simple(boxes, scores, iou):
    order = np.argsort(-scores); keep = []
    while len(order):
        i = order[0]; keep.append(i); order = order[1:]
        if not len(order): break
        x1 = np.maximum(boxes[i,0],boxes[order,0]); x2 = np.minimum(boxes[i,2],boxes[order,2])
        y1 = np.maximum(boxes[i,1],boxes[order,1]); y2 = np.minimum(boxes[i,3],boxes[order,3])
        inter = np.maximum(0,x2-x1)*np.maximum(0,y2-y1)
        ai = (boxes[i,2]-boxes[i,0])*(boxes[i,3]-boxes[i,1]); aj = (boxes[order,2]-boxes[order,0])*(boxes[order,3]-boxes[order,1])
        iou_v = inter/(ai+aj-inter+1e-9); order = order[iou_v <= iou]
    return np.asarray(keep, dtype=int)

def decode(out0, conf=0.25, iou=0.7, maxdet=300):
    p = out0[0].T
    bw = p[:,:4]; sc = p[:,4:]
    cid = sc.argmax(1); cf = sc[np.arange(len(cid)), cid]
    m = cf >= conf
    bw, cf, cid = bw[m], cf[m], cid[m]
    if not len(cf): return np.empty((0,4)), np.empty(0), np.empty(0,dtype=int)
    cx,cy,w,h = bw.T
    bb = np.stack([cx-w/2,cy-h/2,cx+w/2,cy+h/2],1)
    o = np.argsort(-cf)[:maxdet]; bb,cf,cid = bb[o],cf[o],cid[o]
    shifted = bb + (cid.astype(np.float32)*7680)[:,None]
    k = nms_simple(shifted, cf, iou)
    return bb[k], cf[k], cid[k]

val_paths = json.load(open(f"{CALIB}/manifest.json"))["val"][:10]

from rknn.api import RKNN
rk = RKNN(verbose=False)
rk.load_rknn(RKNN_PATH)
rk.init_runtime()
import onnxruntime as ort
sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])

print(f"{'img':22s} {'onnx_max':>9s} {'rknn_max':>9s} {'onnx_det':>9s} {'rknn_det':>9s} {'onnx_p99':>9s} {'rknn_p99':>9s}")
all_onx_max=[]; all_rk_max=[]
for pth in val_paths:
    img = cv2.imread(pth)
    if img is None: continue
    img_rgb,_,_,_ = letterbox_np(img, 640)
    rk_out = np.asarray(rk.inference(inputs=[img_rgb[None].astype(np.uint8)])[0], dtype=np.float32)
    x = img_rgb.astype(np.float32).transpose(2,0,1)[None]/255.0
    on_out = sess.run(None, {"images": x})[0]
    on_sc = on_out[0,4:]; rk_sc = rk_out[0,4:]
    on_max = float(on_sc.max()); rk_max = float(rk_sc.max())
    on_p99 = float(np.percentile(on_sc, 99)); rk_p99 = float(np.percentile(rk_sc, 99))
    _,co,_ = decode(on_out, 0.25); _,cr,_ = decode(rk_out, 0.25)
    all_onx_max.append(on_max); all_rk_max.append(rk_max)
    name = "/".join(pth.split("/")[-2:])
    print(f"{name:22s} {on_max:9.4f} {rk_max:9.4f} {len(co):9d} {len(cr):9d} {on_p99:9.4f} {rk_p99:9.4f}")

print()
print(f"onnx max-score mean={np.mean(all_onx_max):.4f}  rknn max-score mean={np.mean(all_rk_max):.4f}")
print(f"onnx max-score 范围=[{min(all_onx_max):.4f},{max(all_onx_max):.4f}]")
print(f"rknn max-score 范围=[{min(all_rk_max):.4f},{max(all_rk_max):.4f}]")
