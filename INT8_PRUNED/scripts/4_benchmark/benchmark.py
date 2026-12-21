# -*- coding: utf-8 -*-
"""YOLO26s 三引擎推理基准测试: ONNX(CPU) vs RKNN FP16 vs RKNN INT8(拆分版)。

计时规范沿用 FP16/benchmark.py: 每轮记录 preprocess/inference/postprocess/total 四阶段,
输出 mean/median/p95/min/max + FPS, 支持 --json。

用法 (WSL 模拟器, 从 ONNX 现 build):
    python benchmark.py --runs 100
    python benchmark.py --runs 50 --engines onnx,int8 --json bench.json
板端 (RK3588, 装 rknnlite, 直接加载现成 .rknn):
    python benchmark.py --mode board --runs 200
    (模型/图片默认路径脚本相对自动解析: FP16/ 与 INT8_PRUNED/ 同级布局; 亦可显式指定)
    python benchmark.py --mode board --fp16-rknn <路径> --int8-rknn <路径> <图片>

⚠️ 模拟器模式 (默认) 的耗时是 x86 主机 CPU 上模拟执行的时间, **不代表 RK3588 NPU 性能**;
   FP16/INT8 的相对速度在模拟器上亦仅弱参考。真实性能请在板端用 --mode board 实测。
   ONNX 引擎为 x86 CPU 真实测量 (ort CPUExecutionProvider)。
"""
import argparse
import json
import sys
import time

import numpy as np

import rknn_common as C


def parse_args():
    ap = argparse.ArgumentParser(description="YOLO26s ONNX/FP16/INT8 推理基准测试",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("image", nargs="?", default=None,
                    help="测试图片 (默认: FP16/bus.jpg, 相对路径自动解析; 无则 manifest 验证集第 1 张)")
    ap.add_argument("--mode", choices=["sim", "board"], default="sim",
                    help="sim=x86 模拟器(从 ONNX 现 build); board=板端加载现成 .rknn")
    ap.add_argument("--engines", default="onnx,fp16,int8", help="逗号分隔: onnx,fp16,int8")
    ap.add_argument("--runs", type=int, default=100, help="统计次数")
    ap.add_argument("--warmup", type=int, default=10, help="预热次数(不计入统计)")
    ap.add_argument("--conf", type=float, default=0.25, help="后处理置信度阈值")
    ap.add_argument("--json", default=None, help="结果 JSON 输出路径")
    p = C.default_paths()
    ap.add_argument("--onnx", default=p["onnx"])
    ap.add_argument("--fp16-onnx", default=p["fp16_onnx"])
    ap.add_argument("--int8-onnx", default=p["int8_onnx"])
    ap.add_argument("--fp16-rknn", default=p["fp16_rknn"], help="board 模式: FP16 .rknn 路径")
    ap.add_argument("--int8-rknn", default=p["int8_rknn"], help="board 模式: INT8 .rknn 路径")
    ap.add_argument("--dataset", default=p["dataset"], help="sim 模式 INT8 校准集")
    ap.add_argument("--manifest", default=p["manifest"])
    return ap.parse_args()


def main():
    args = parse_args()
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    image_path = args.image or C.resolve_default_image(args.manifest)

    import cv2
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"读取图片失败: {image_path}", file=sys.stderr)
        return 1

    print(f"图片: {image_path}  模式: {args.mode}  引擎: {engines}  "
          f"runs={args.runs} warmup={args.warmup}")
    if args.mode == "sim":
        print("⚠️  模拟器模式: 耗时为 x86 主机 CPU 模拟执行时间, 不代表 RK3588 NPU 性能;"
              " 板端请用 --mode board 实测。")

    results = {}
    paths = C.default_paths(onnx=args.onnx, fp16_onnx=args.fp16_onnx, int8_onnx=args.int8_onnx,
                            fp16_rknn=args.fp16_rknn, int8_rknn=args.int8_rknn, dataset=args.dataset)
    dp = C.default_paths()
    for name in engines:
        action, msg = C.check_engine_ready(name, args.mode, paths, dp)
        if action == "error":
            print(msg, file=sys.stderr)
            return 1
        if action == "skip":
            print(f"\n=== 引擎 {name} ({args.mode}) ===\n  [跳过] {msg}")
            continue
        print(f"\n=== 引擎 {name} ({args.mode}) ===", flush=True)
        t_load = time.time()
        eng = C.make_engine(name, args.mode, paths)
        print(f"  加载/构建耗时: {time.time()-t_load:.1f}s", flush=True)
        try:
            for _ in range(max(0, args.warmup)):
                pre = eng.preprocess(img)
                raw = eng.infer(pre)
                out0 = eng.to_out0(raw)
                C.decode(out0, args.conf)
            records = {k: [] for k in C.METRICS}
            ndets = 0
            for _ in range(args.runs):
                t0 = time.perf_counter()
                pre = eng.preprocess(img)
                t1 = time.perf_counter()
                raw = eng.infer(pre)
                t2 = time.perf_counter()
                out0 = eng.to_out0(raw)
                dets = C.decode(out0, args.conf)
                t3 = time.perf_counter()
                ndets = len(dets[0])
                records["preprocess_ms"].append((t1 - t0) * 1e3)
                records["inference_ms"].append((t2 - t1) * 1e3)
                records["postprocess_ms"].append((t3 - t2) * 1e3)
                records["total_ms"].append((t3 - t0) * 1e3)
            stats = {k: C.summarize(v) for k, v in records.items()}
            fps = 1000.0 / stats["total_ms"]["mean"] if stats["total_ms"]["mean"] > 0 else 0.0
            results[name] = {"stats": stats, "fps": fps, "detections": ndets,
                             "runs": args.runs, "warmup": args.warmup, "mode": args.mode}
            print(f"  检测数: {ndets}   FPS(单帧串行): {fps:.2f}")
            labels = {"preprocess_ms": "预处理", "inference_ms": "推理",
                      "postprocess_ms": "后处理", "total_ms": "合计"}
            print(f"  {'阶段':<10}{'mean':>10}{'median':>10}{'p95':>10}{'min':>10}{'max':>10}")
            for k in C.METRICS:
                s = stats[k]
                print(f"  {labels[k]:<8}{s['mean']:>12.2f}{s['median']:>12.2f}"
                      f"{s['p95']:>10.2f}{s['min']:>10.2f}{s['max']:>10.2f}")
        finally:
            eng.release()

    if not results:
        print("没有引擎成功运行（见上方跳过/报错信息）", file=sys.stderr)
        return 1

    # 汇总表
    if len(results) > 1:
        print("\n=== 汇总 (mean ms / FPS) ===")
        print(f"{'引擎':<8}{'预处理':>10}{'推理':>10}{'后处理':>10}{'合计':>10}{'FPS':>8}")
        for name, r in results.items():
            s = r["stats"]
            print(f"{name:<8}{s['preprocess_ms']['mean']:>12.2f}{s['inference_ms']['mean']:>12.2f}"
                  f"{s['postprocess_ms']['mean']:>12.2f}{s['total_ms']['mean']:>12.2f}{r['fps']:>8.2f}")

    if args.json:
        out = {"image": image_path, "mode": args.mode, "conf": args.conf,
               "note_sim": "模拟器耗时=x86 主机 CPU, 非 NPU 性能" if args.mode == "sim" else "板端实测",
               "results": {k: {"fps": v["fps"], "detections": v["detections"],
                               "timings_ms": {m: {kk: round(vv, 3) for kk, vv in s.items()}
                                              for m, s in v["stats"].items()}}
                           for k, v in results.items()}}
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\nJSON -> {args.json}")
    print("\nBENCHMARK: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())