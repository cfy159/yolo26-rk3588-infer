# -*- coding: utf-8 -*-
"""YOLO26s 三引擎检测级对比验证: ONNX(CPU) vs RKNN FP16 vs RKNN INT8(拆分版)。

对验证集逐图跑三个引擎, 用同一套后处理 (rknn_common.decode, conf 默认 0.25) 解码检测框,
做两两对比 (以更高精度引擎为基准):
  - 每引擎: 检测数 mean、max 分数 mean
  - 每对: IoU>=0.5 同类匹配率、匹配框平均 IoU、检测数比

用法:
    python compare_models.py                      # 模拟器模式, 全部 70 张
    python compare_models.py --limit 10           # 前 10 张快速冒烟
    python compare_models.py --mode board         # 板端 (加载现成 .rknn)
    python compare_models.py --json compare.json
"""
import argparse
import json
import sys
import time

import numpy as np

import rknn_common as C


def parse_args():
    ap = argparse.ArgumentParser(description="YOLO26s ONNX/FP16/INT8 检测级对比",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--mode", choices=["sim", "board"], default="sim")
    ap.add_argument("--engines", default="onnx,fp16,int8")
    ap.add_argument("--limit", type=int, default=None, help="最多用前 N 张验证图 (默认全部)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU 阈值")
    ap.add_argument("--match-iou", type=float, default=0.5, help="跨引擎匹配 IoU 阈值")
    ap.add_argument("--json", default=None)
    p = C.default_paths()
    ap.add_argument("--onnx", default=p["onnx"])
    ap.add_argument("--fp16-onnx", default=p["fp16_onnx"])
    ap.add_argument("--int8-onnx", default=p["int8_onnx"])
    ap.add_argument("--fp16-rknn", default=p["fp16_rknn"])
    ap.add_argument("--int8-rknn", default=p["int8_rknn"])
    ap.add_argument("--dataset", default=p["dataset"])
    ap.add_argument("--manifest", default=p["manifest"])
    return ap.parse_args()


def main():
    args = parse_args()
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    paths = C.default_paths(onnx=args.onnx, fp16_onnx=args.fp16_onnx, int8_onnx=args.int8_onnx,
                            fp16_rknn=args.fp16_rknn, int8_rknn=args.int8_rknn, dataset=args.dataset)
    imgs = C.resolve_image_list(args.manifest, args.limit)
    print(f"对比 {len(imgs)} 张  模式={args.mode}  引擎={engines}  conf={args.conf}")

    import cv2
    engs = {}
    dp = C.default_paths()
    for name in engines:
        action, msg = C.check_engine_ready(name, args.mode, paths, dp)
        if action == "error":
            print(msg, file=sys.stderr)
            return 1
        if action == "skip":
            print(f"  [{name}] [跳过] {msg}")
            continue
        t0 = time.time()
        engs[name] = C.make_engine(name, args.mode, paths)
        print(f"  [{name}] 就绪 ({time.time()-t0:.1f}s)", flush=True)
    engines = [n for n in engines if n in engs]
    if not engs:
        print("没有引擎成功加载（见上方跳过/报错信息）", file=sys.stderr)
        return 1

    # 逐图逐引擎推理 + 解码
    dets = {n: [] for n in engines}   # (boxes, confs, cids)
    maxsc = {n: [] for n in engines}
    ndet = {n: [] for n in engines}
    t_start = time.time()
    try:
        for i, pth in enumerate(imgs):
            img = cv2.imread(str(pth))
            if img is None:
                continue
            for name in engines:
                eng = engs[name]
                pre = eng.preprocess(img)
                raw = eng.infer(pre)
                out0 = eng.to_out0(raw)
                b, c, l = C.decode(out0, args.conf, args.iou)
                dets[name].append((b, c, l))
                maxsc[name].append(float(out0[0, 4:].max()))
                ndet[name].append(len(b))
            if (i + 1) % 20 == 0:
                print(f"  ... {i+1}/{len(imgs)}", flush=True)
    finally:
        for eng in engs.values():
            eng.release()
    print(f"  推理+解码耗时: {time.time()-t_start:.1f}s")

    # 每引擎统计
    print(f"\n=== 每引擎统计 ({len(imgs)} 张) ===")
    print(f"{'引擎':<8}{'检测数mean':>12}{'max分数mean':>14}")
    for name in engines:
        print(f"{name:<8}{np.mean(ndet[name]):>14.2f}{np.mean(maxsc[name]):>16.4f}")

    # 两两对比 (基准 = 列表中更靠后/更高精度者: onnx 为最终基准, fp16 次之)
    order = {"onnx": 0, "fp16": 1, "int8": 2}
    pairs = []
    present = sorted(engines, key=lambda n: order.get(n, 9))
    for i in range(len(present)):
        for j in range(i + 1, len(present)):
            cand, ref = present[i], present[j]   # ref 精度更高, 作基准
            pairs.append((cand, ref))

    print(f"\n=== 两两对比 (基准=右侧引擎, IoU>={args.match_iou} 同类匹配) ===")
    pair_results = {}
    for cand, ref in pairs:
        tot = matched = 0
        ious = []
        for (bc, cc, lc), (br, cr, lr) in zip(dets[cand], dets[ref]):
            m, t, mi = C.match_detections(br, bc, lr, lc, args.match_iou)
            tot += t; matched += m
            if mi:
                ious.append(mi)
        rate = matched / max(tot, 1) * 100
        pair_results[f"{cand}_vs_{ref}"] = {
            "ref_dets_total": tot, "matched": matched, "match_rate_pct": round(rate, 1),
            "mean_iou_matched": round(float(np.mean(ious)), 4) if ious else None,
            "cand_dets_mean": round(float(np.mean(ndet[cand])), 2),
            "ref_dets_mean": round(float(np.mean(ndet[ref])), 2),
        }
        print(f"  {cand} vs {ref}: 匹配 {matched}/{tot} = {rate:.1f}%   "
              f"匹配框平均IoU={pair_results[f'{cand}_vs_{ref}']['mean_iou_matched']}   "
              f"检测数 {np.mean(ndet[cand]):.2f} vs {np.mean(ndet[ref]):.2f}")

    if args.json:
        out = {"mode": args.mode, "n_images": len(imgs), "conf": args.conf,
               "match_iou": args.match_iou,
               "per_engine": {n: {"dets_mean": round(float(np.mean(ndet[n])), 3),
                                  "max_score_mean": round(float(np.mean(maxsc[n])), 4)}
                              for n in engines},
               "pairs": pair_results}
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\nJSON -> {args.json}")
    print("\nCOMPARE: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())