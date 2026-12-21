# -*- coding: utf-8 -*-
"""生成 INT8 量化校准集 / 重要性测量集 / 验证集。

来源:
  - /home/gx/yolo11_convert_new/datas/*.jpg  (用户既有场景图, 52 张)
  - /home/gx/yolo26_prune/bus.jpg            (典型街景)
增强: 水平翻转 / 80% 中心裁剪 / 亮度±25% / 对比度±25%
所有图 letterbox 到 640x640 (pad=114, 与板端预处理一致), 存 JPEG q95。

划分:
  calib/  : 校准+重要性测量+BN重校准用 (除 holdout 源图外的全部增强变体)
  val/    : 验证用 holdout 源图 (不进入校准, 避免数据泄漏)
  datasets.txt : 供 rknn-toolkit2 build(dataset=...) 使用
"""
import os, glob, json, random
import cv2
import numpy as np

SRC_DIRS = ["/home/gx/yolo11_convert_new/datas"]
EXTRA = ["/home/gx/yolo26_prune/bus.jpg"]
OUT = "/home/gx/yolo26_calibration"
IMGSZ = 640
random.seed(20261217)

def letterbox(img, size=IMGSZ, pad=114):
    h, w = img.shape[:2]
    r = min(size / w, size / h)
    nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), pad, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

def augmentations(img_bgr):
    """返回 (name, img) 列表, 含原图。"""
    outs = [("orig", img_bgr)]
    outs.append(("flip", cv2.flip(img_bgr, 1)))
    h, w = img_bgr.shape[:2]
    cw, ch = int(w * 0.8), int(h * 0.8)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    outs.append(("crop80", img_bgr[y0:y0 + ch, x0:x0 + cw]))
    for tag, a in (("bright+", 1.25), ("bright-", 0.75)):
        outs.append((tag, np.clip(img_bgr.astype(np.float32) * a, 0, 255).astype(np.uint8)))
    for tag, a in (("contrast+", 1.25), ("contrast-", 0.75)):
        f = img_bgr.astype(np.float32)
        mean = f.mean()
        outs.append((tag, np.clip((f - mean) * a + mean, 0, 255).astype(np.uint8)))
    return outs

def main():
    os.makedirs(f"{OUT}/calib", exist_ok=True)
    os.makedirs(f"{OUT}/val", exist_ok=True)
    srcs = []
    for d in SRC_DIRS:
        srcs += sorted(glob.glob(os.path.join(d, "*.jpg")))
    srcs += [p for p in EXTRA if os.path.isfile(p)]
    # holdout: 随机抽 10 张源图只进 val
    holdout = set(random.sample(srcs, min(10, len(srcs))))
    n_cal = n_val = 0
    manifest = {"calib": [], "val": []}
    for s in srcs:
        img = cv2.imread(s)
        if img is None:
            print("skip unreadable:", s)
            continue
        split = "val" if s in holdout else "calib"
        for name, aimg in augmentations(img):
            lb = letterbox(aimg)
            fn = f"{os.path.splitext(os.path.basename(s))[0]}_{name}.jpg"
            path = os.path.join(OUT, split, fn)
            cv2.imwrite(path, cv2.cvtColor(lb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            manifest[split].append(path)
            if split == "calib":
                n_cal += 1
            else:
                n_val += 1
    with open(f"{OUT}/datasets.txt", "w") as f:
        f.write("\n".join(manifest["calib"]) + "\n")
    with open(f"{OUT}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"calib={n_cal} val={n_val} holdout_srcs={len(holdout)}")
    print("OUT:", OUT)

if __name__ == "__main__":
    main()