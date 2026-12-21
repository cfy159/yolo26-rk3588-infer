# -*- coding: utf-8 -*-
"""benchmark / compare_models 共享模块。

后处理语义与 FP16/yolo26_rknn (preprocessing.py/postprocessing.py) 及
convert_rknn_int8.py 完全一致; 计时指标沿用 FP16/benchmark.py 的
METRICS = (preprocess_ms, inference_ms, postprocess_ms, total_ms) 规范。

引擎抽象 (三种, 统一接口):
  OnnxEngine   : onnxruntime CPU, float NCHW /255 输入, 单输出 output0
  RknnEngine   : RKNN 引擎 (fp16 / int8-split)
                 mode=board: load_rknn(现成 .rknn, 仅 rknnlite——板端只有 rknn-toolkit-lite2)
                 mode=sim  : x86 模拟器, 从 ONNX 现 build (load_rknn 不支持模拟器推理)
                 输入 uint8 RGB NHWC (mean=0/std=255 在模型内)
                 int8 为三输出拆分版 -> assemble_split 拼回 (1,84,8400) 伪 output0
"""
import statistics
import time
from pathlib import Path

import numpy as np

METRICS = ("preprocess_ms", "inference_ms", "postprocess_ms", "total_ms")

# ---- 默认路径 (全部相对解析, 无硬编码绝对路径; 板端/WSL 通用) ----
# 布局假设: <项目根>/FP16/ 与 <项目根>/INT8_PRUNED/ 同级
# (板端即 ~/FP16 与 ~/INT8_PRUNED; WSL 即 yolo26/FP16 与 yolo26/INT8_PRUNED)。
# sim 模式专用资源 (INT8 build 的拆分 ONNX + 校准集) 按家目录解析; board 模式不需要。
SCRIPT_DIR = Path(__file__).resolve().parent          # .../INT8_PRUNED/scripts/4_benchmark
DELIVERY_ROOT = SCRIPT_DIR.parent.parent              # .../INT8_PRUNED
PROJECT_ROOT = DELIVERY_ROOT.parent                   # 项目根 (FP16/ 的同级目录)
FP16_DIR = PROJECT_ROOT / "FP16"
_HOME = Path.home()

DEF_ONNX = FP16_DIR / "yolo26s.onnx"                                    # FP16 同源 (md5 一致)
DEF_INT8_ONNX = _HOME / "yolo26_prune" / "yolo26s_split_final.onnx"     # 输出拆分版 (sim 专用)
DEF_FP16_RKNN = FP16_DIR / "yolo26s_rknn_model" / "yolo26s-rk3588.rknn"
DEF_INT8_RKNN = DELIVERY_ROOT / "yolo26s_int8_rknn_model" / "yolo26s_int8-rk3588.rknn"
DEF_DATASET = _HOME / "yolo26_calibration" / "datasets.txt"             # sim 专用
DEF_MANIFEST = _HOME / "yolo26_calibration" / "manifest.json"           # 验证集图列表


# ---------------- 预处理 / 后处理 (与 FP16 管线一致) ----------------
def letterbox_np(img_bgr, size=640, pad=114):
    import cv2
    h, w = img_bgr.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), pad, dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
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
    """(1,84,8400) -> (boxes xyxy, confs, class_ids)。与 FP16 postprocessing.py 语义一致。"""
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


def assemble_split(outputs):
    """INT8 拆分版 [output_box, output_logits, output_scores] -> 伪 output0 (1,84,8400)。
    分数优先取 output_scores (int8 分辨率 ~0.003, 比 CPU-sigmoid(logits) 路径更细)。"""
    box = np.asarray(outputs[0], dtype=np.float32)
    if len(outputs) > 2:
        scores = np.asarray(outputs[2], dtype=np.float32)
    else:
        logits = np.asarray(outputs[1], dtype=np.float32)
        scores = 1.0 / (1.0 + np.exp(-logits))
    return np.concatenate([box, scores], axis=1)


def iou_matrix(a, b):
    """a:(N,4) b:(M,4) xyxy -> (N,M) IoU 矩阵"""
    if len(a) == 0 or len(b) == 0:
        return np.empty((len(a), len(b)))
    x1 = np.maximum(a[:, 0:1], b[:, 0][None, :]); x2 = np.minimum(a[:, 2:3], b[:, 2][None, :])
    y1 = np.maximum(a[:, 1:2], b[:, 1][None, :]); y2 = np.minimum(a[:, 3:4], b[:, 3][None, :])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def match_detections(ref, cand, ref_cls, cand_cls, iou_thres=0.5):
    """以 ref 为基准: 每个 ref 框找同类 cand 框最大 IoU, >=thres 记匹配。
    返回 (matched, total, mean_iou_matched, mean_abs_dconf 占位0)。"""
    iou = iou_matrix(ref, cand)
    matched = 0; ious = []
    for i in range(len(ref)):
        same = cand_cls == ref_cls[i]
        if not same.any():
            continue
        j_best = int(np.argmax(np.where(same, iou[i], -1)))
        if iou[i, j_best] >= iou_thres:
            matched += 1
            ious.append(float(iou[i, j_best]))
    return matched, len(ref), (float(np.mean(ious)) if ious else 0.0)


def summarize(values):
    """与 FP16/benchmark.py summarize 一致。"""
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "p95": sorted(values)[max(0, int(len(values) * 0.95) - 1)],
    }


# ---------------- 引擎 ----------------
class OnnxEngine:
    name = "onnx"

    def __init__(self, path):
        import onnxruntime as ort
        provs = ort.get_available_providers()
        if "CUDAExecutionProvider" in provs:
            prov_list = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self.provider = "CUDAExecutionProvider"
        else:
            prov_list = ["CPUExecutionProvider"]
            self.provider = "CPUExecutionProvider"
        self.sess = ort.InferenceSession(path, providers=prov_list)
        self.in_name = self.sess.get_inputs()[0].name

    def preprocess(self, img_bgr, size=640):
        rgb, r, left, top = letterbox_np(img_bgr, size)
        x = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        return {"x": x, "meta": (r, left, top)}

    def infer(self, pre):
        return self.sess.run(None, {self.in_name: pre["x"]})

    @staticmethod
    def to_out0(raw):
        return np.asarray(raw[0], dtype=np.float32)

    def release(self):
        self.sess = None


class RknnEngine:
    """mode='board': load_rknn 现成 .rknn (板端, rknnlite 优先)。
    mode='sim': x86 模拟器, 从 ONNX 现 build (load_rknn 不支持模拟器推理)。"""

    def __init__(self, name, mode, rknn_path=None, onnx_path=None, dataset=None,
                 quant=True, split=False, float16=False, verbose=False):
        self.name = name
        self.mode = mode
        self.split = split
        self._rk = None
        if mode == "board":
            self._load_board(rknn_path, verbose)
        else:
            self._build_sim(onnx_path, dataset, quant, float16, verbose)

    def _load_board(self, path, verbose):
        if path is None:
            raise ValueError("board 模式需要 --*-rknn 路径")
        try:
            from rknnlite.api import RKNNLite as Cls
        except ImportError:
            raise RuntimeError(
                "board 模式需要 rknnlite (from rknnlite.api import RKNNLite)；"
                "请在 RK3588 板端安装 rknn-toolkit-lite2 后运行，"
                "PC/WSL 上请改用 --mode sim。") from None
        rk = Cls(verbose=verbose)
        ret = rk.load_rknn(str(path))
        if ret != 0:
            raise RuntimeError(f"load_rknn 失败 ret={ret}: {path}")
        ret = rk.init_runtime()
        if ret != 0:
            raise RuntimeError(f"init_runtime 失败 ret={ret} (board 模式需在 RK3588 板端运行)")
        self._rk = rk

    def _build_sim(self, onnx_path, dataset, quant, float16, verbose):
        from rknn.api import RKNN
        rk = RKNN(verbose=verbose)
        cfg = dict(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform="rk3588")
        if float16:
            cfg["float_dtype"] = "float16"
        else:
            cfg["quantized_algorithm"] = "normal"
            cfg["quantized_method"] = "channel"
        ret = rk.config(**cfg)
        if ret != 0:
            raise RuntimeError("config 失败")
        ret = rk.load_onnx(model=onnx_path)
        if ret != 0:
            raise RuntimeError(f"load_onnx 失败: {onnx_path}")
        t0 = time.time()
        if quant:
            ret = rk.build(do_quantization=True, dataset=dataset, rknn_batch_size=1)
        else:
            ret = rk.build(do_quantization=False, rknn_batch_size=1)
        if ret != 0:
            raise RuntimeError("build 失败")
        print(f"  [{self.name}] sim build 完成 ({time.time()-t0:.1f}s)", flush=True)
        ret = rk.init_runtime()
        if ret != 0:
            raise RuntimeError("init_runtime 失败")
        self._rk = rk

    def preprocess(self, img_bgr, size=640):
        rgb, r, left, top = letterbox_np(img_bgr, size)
        return {"x": rgb[None].astype(np.uint8), "meta": (r, left, top)}

    def infer(self, pre):
        return self._rk.inference(inputs=[pre["x"]])

    def to_out0(self, raw):
        raw = [np.asarray(o, dtype=np.float32) for o in raw]
        if self.split or len(raw) > 1:
            return assemble_split(raw)
        return raw[0]

    def release(self):
        try:
            self._rk.release()
        except Exception:
            pass
        self._rk = None


def make_engine(name, mode, paths, verbose=False):
    if name == "onnx":
        return OnnxEngine(paths["onnx"])
    if name == "fp16":
        if mode == "board":
            return RknnEngine("fp16", mode, rknn_path=paths["fp16_rknn"], verbose=verbose)
        return RknnEngine("fp16", mode, onnx_path=paths["fp16_onnx"], quant=False, float16=True, verbose=verbose)
    if name == "int8":
        if mode == "board":
            return RknnEngine("int8", mode, rknn_path=paths["int8_rknn"], split=True, verbose=verbose)
        return RknnEngine("int8", mode, onnx_path=paths["int8_onnx"], dataset=paths["dataset"],
                          quant=True, split=True, verbose=verbose)
    raise ValueError(f"未知引擎: {name}")


def default_paths(**over):
    p = dict(onnx=DEF_ONNX, fp16_onnx=DEF_ONNX, int8_onnx=DEF_INT8_ONNX,
             fp16_rknn=DEF_FP16_RKNN, int8_rknn=DEF_INT8_RKNN,
             dataset=DEF_DATASET, manifest=DEF_MANIFEST)
    p.update({k: v for k, v in over.items() if v})
    return p


def val_paths(manifest=DEF_MANIFEST, limit=None):
    import json
    ps = json.load(open(str(manifest)))["val"]
    return ps[:limit] if limit else ps


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_default_image(manifest=None):
    """benchmark 默认测试图: FP16/bus.jpg -> 脚本/交付/当前目录 bus.jpg -> manifest val[0]。"""
    candidates = [FP16_DIR / "bus.jpg", SCRIPT_DIR / "bus.jpg",
                  DELIVERY_ROOT / "bus.jpg", Path.cwd() / "bus.jpg"]
    for c in candidates:
        if c.is_file():
            return c
    if manifest and Path(str(manifest)).is_file():
        return val_paths(manifest, 1)[0]
    raise FileNotFoundError(
        "未找到默认测试图片 (bus.jpg)，已尝试:\n  " +
        "\n  ".join(str(c) for c in candidates) +
        "\n请以位置参数指定图片路径。")


def resolve_image_list(manifest=None, limit=None):
    """compare 图片列表: manifest val[:limit]; 无 manifest 时扫描候选目录中的图片。"""
    if manifest and Path(str(manifest)).is_file():
        return val_paths(manifest, limit)
    for d in (FP16_DIR, SCRIPT_DIR, DELIVERY_ROOT, Path.cwd()):
        if d.is_dir():
            imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)
            if imgs:
                return imgs[:limit] if limit else imgs
    raise FileNotFoundError(
        "无可用图片（manifest 不存在且候选目录均无图片）；"
        "请指定 --manifest 或把图片放入 " + str(FP16_DIR))


def engine_model_need(name, mode, paths):
    """引擎所需的关键资源: (default_paths 键名, 路径)。"""
    if name == "onnx":
        return "onnx", paths["onnx"]
    if name == "fp16":
        return ("fp16_rknn", paths["fp16_rknn"]) if mode == "board" \
            else ("fp16_onnx", paths["fp16_onnx"])
    if name == "int8":
        return ("int8_rknn", paths["int8_rknn"]) if mode == "board" \
            else ("int8_onnx", paths["int8_onnx"])
    raise ValueError(f"未知引擎: {name}")


def check_engine_ready(name, mode, paths, dp):
    """引擎资源检查 -> (action, msg), action ∈ ok/skip/error。
    skip=默认路径缺失(警告并跳过该引擎); error=CLI 显式指定的路径缺失(报错退出)。"""
    key, val = engine_model_need(name, mode, paths)
    cli = "--" + key.replace("_", "-")
    if not Path(str(val)).is_file():
        if str(val) == str(dp[key]):
            return "skip", (f"模型文件不存在(默认路径): {val}\n"
                            f"  可用 {cli} <路径> 显式指定, 或用 --engines 去掉 {name}")
        return "error", f"{cli} 指定的模型文件不存在: {val}"
    if name == "int8" and mode == "sim" and not Path(str(paths["dataset"])).is_file():
        if str(paths["dataset"]) == str(dp["dataset"]):
            return "skip", (f"校准集不存在(默认路径): {paths['dataset']}\n"
                            f"  sim 模式 INT8 build 需要校准集(见 README 复现说明); 板端请用 --mode board")
        return "error", f"--dataset 指定的校准集不存在: {paths['dataset']}"
    return "ok", ""