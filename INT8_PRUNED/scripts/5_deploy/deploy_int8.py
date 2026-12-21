# -*- coding: utf-8 -*-
"""YOLO26s INT8 RK3588 板端部署脚本（自包含）。

仅依赖 numpy / opencv / rknn-toolkit-lite2 (rknnlite)，不依赖 FP16/yolo26_rknn 包；
CLI、计时、可视化、YOLO txt 输出等约定与 FP16/detect_image.py、detect_camera.py 对齐。

INT8 模型特性（本脚本已自动处理，详见 INT8_PRUNED/docs/ lesson04/lesson05）:
  - 模型为三输出拆分版: output_box (1,4,8400) / output_logits (1,80,8400) /
    output_scores (1,80,8400)。分数取 output_scores（NPU sigmoid，分辨率更细），
    拼装成 (1,84,8400) 伪 output0 后走标准解码。单输出模型（如 FP16 版）同样兼容。
  - 输入: uint8 RGB NHWC（letterbox 640 / pad 114），mean=0/std=255 已烘焙进模型。
  - 后处理: 先按分数取 top-300，再类别感知 NMS（偏移 7680，与 Ultralytics 一致），
    坐标从 640 输入尺度还原回原图尺度。
  - 暗光/弱响应场景: INT8 单图 max 分数可降 ~0.1（docs/ lesson04 img_12_orig 案例），
    建议 conf 下调至 0.15~0.20；box 精度 ~±1.3px（int8 输出量化固有）。

用法（RK3588 板端）:
    python deploy_int8.py photo.jpg                    # 单图 -> photo_result.jpg
    python deploy_int8.py photo.jpg --show --conf 0.2  # 弹窗口显示
    python deploy_int8.py photo.jpg --json det.json    # 同时输出 JSON
    python deploy_int8.py images_dir/                  # 批量 -> <dir>/results_int8/
    python deploy_int8.py 0                            # 摄像头实时（FPS 叠加）
    python deploy_int8.py rtsp://ip/stream --save-video out.mp4

PC 上验证流程（无需 rknnlite, 需 onnxruntime; 非 NPU 性能）:
    python deploy_int8.py photo.jpg --onnx-model yolo26s_split_final.onnx
"""
from __future__ import annotations

import argparse
import colorsys
import json
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MODEL_FILENAME = "yolo26s_int8-rk3588.rknn"


def resolve_model_path() -> Path:
    """模型路径解析（--model 未指定时按序尝试）:
    1) 脚本同级的 yolo26s_int8_rknn_model/（板端典型布局: 脚本与模型目录并排）
    2) 交付目录布局 INT8_PRUNED/scripts/5_deploy/ -> INT8_PRUNED/yolo26s_int8_rknn_model/
    3) 当前工作目录
    """
    candidates = [
        SCRIPT_DIR / "yolo26s_int8_rknn_model" / MODEL_FILENAME,
        SCRIPT_DIR.parent.parent / "yolo26s_int8_rknn_model" / MODEL_FILENAME,
        Path.cwd() / MODEL_FILENAME,
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError("未找到模型 " + MODEL_FILENAME + "，已尝试:\n  " +
                            "\n  ".join(str(c) for c in candidates) +
                            "\n请用 --model 指定 .rknn 路径。")

# COCO-80 类别名（模型为 COCO 预训练剪枝版，80 类不变）
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

_CORE_MASK_ATTRS = {
    "0": "NPU_CORE_0", "1": "NPU_CORE_1", "2": "NPU_CORE_2",
    "0_1": "NPU_CORE_0_1", "0_1_2": "NPU_CORE_0_1_2", "auto": "NPU_CORE_AUTO",
}


# ---------------- 小工具（与 FP16/yolo26_rknn/utils.py 同约定） ----------------
def imread(path) -> Optional[np.ndarray]:
    path = str(path)
    image = cv2.imread(path, cv2.IMREAD_COLOR) if path.isascii() else None
    if image is not None:
        return image
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def imwrite(path, image) -> bool:
    path = str(path)
    suffix = Path(path).suffix or ".jpg"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        return False
    try:
        encoded.tofile(path)
        return True
    except OSError:
        return False


def is_display_available() -> bool:
    if sys.platform.startswith("win") or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def parse_video_source(source: str) -> Union[int, str]:
    text = str(source)
    return int(text) if text.isdigit() else text


# ---------------- 预处理（与验证管线一致: letterbox 640 / pad 114） ----------------
def letterbox_np(img_bgr: np.ndarray, size: int = 640, pad: int = 114):
    h, w = img_bgr.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), pad, dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), r, left, top


# ---------------- 可视化（与 FP16/yolo26_rknn/visualization.py 同约定） ----------------
def class_color(class_id: int) -> Tuple[int, int, int]:
    hue = (class_id * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)  # BGR


def draw_detections(image_bgr, detections, names=None, thickness=None):
    """detections: list of (xyxy_原图尺度, conf, class_id)。"""
    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]
    if thickness is None:
        thickness = max(1, int(round(min(height, width) / 400)))
    font_scale = max(0.4, min(height, width) / 1100.0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for xyxy, conf, cid in detections:
        color = class_color(cid)
        x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        name = names[cid] if names and 0 <= cid < len(names) else str(cid)
        label = f"{name} {conf:.2f}"
        (tw, th), base = cv2.getTextSize(label, font, font_scale, thickness)
        top = max(y1 - th - base - 2, 0)
        left = max(0, min(x1, width - tw - 4))
        cv2.rectangle(canvas, (left, top), (left + tw + 2, top + th + base + 2), color, -1)
        cv2.putText(canvas, label, (left + 1, top + th + 1), font, font_scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
    return canvas


# ---------------- 后处理（与 FP16/yolo26_rknn/postprocessing.py 同语义 + 坐标还原） ----------------
def _nms(boxes, scores, iou_thres):
    if boxes.size == 0:
        return np.empty((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    order = np.argsort(-scores, kind="stable")
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        if rest.size == 0:
            break
        inter_w = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        inter_h = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = inter_w * inter_h
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thres]
    return np.asarray(keep, dtype=np.int64)


def _class_aware_nms(boxes, scores, class_ids, iou_thres):
    offset = (class_ids.astype(np.float32) * 7680.0)[:, None]
    return _nms(boxes + offset, scores, iou_thres)


def assemble_split(outputs: Sequence[np.ndarray]) -> np.ndarray:
    """三输出拆分版 -> (1,84,8400) 伪 output0；单输出原样返回。"""
    outs = [np.asarray(o, dtype=np.float32) for o in outputs]
    if len(outs) == 1:
        return outs[0]
    if len(outs) < 3:
        raise RuntimeError(f"意外输出个数 {len(outs)}（期望 1 或 3）")
    box, scores = outs[0], outs[2]  # 分数取 output_scores（NPU sigmoid）
    return np.concatenate([box, scores], axis=1)


def decode_predictions(out0: np.ndarray, conf_thres: float, iou_thres: float,
                       max_det: int = 300, use_nms: bool = True,
                       class_agnostic_nms: bool = False):
    """(1,84,8400) -> (boxes_xyxy 640 尺度, confs, class_ids)。语义同 FP16 postprocessing。"""
    pred = np.asarray(out0, dtype=np.float32)
    if pred.ndim == 3:
        pred = pred[0]
    if pred.shape[0] == 84 and pred.shape[1] != 84:
        pred = pred.T
    boxes_xywh, class_scores = pred[:, :4], pred[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    confs = class_scores[np.arange(class_ids.shape[0]), class_ids]
    mask = confs >= conf_thres
    boxes_xywh, confs, class_ids = boxes_xywh[mask], confs[mask], class_ids[mask]
    if boxes_xywh.shape[0] == 0:
        return (np.empty((0, 4), np.float32), np.empty((0,), np.float32),
                np.empty((0,), np.int32))
    cx, cy, bw, bh = boxes_xywh.T
    boxes = np.stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), axis=1)
    order = np.argsort(-confs, kind="stable")[:max_det]
    boxes, confs, class_ids = boxes[order], confs[order], class_ids[order]
    if use_nms and boxes.shape[0] > 0:
        if class_agnostic_nms:
            keep = _nms(boxes, confs, iou_thres)
        else:
            keep = _class_aware_nms(boxes, confs, class_ids, iou_thres)
        boxes, confs, class_ids = boxes[keep], confs[keep], class_ids[keep]
    return boxes[:max_det], confs[:max_det].astype(np.float32), class_ids[:max_det].astype(np.int32)


# ---------------- 推理引擎（仅 rknnlite；可注入 stub 测试） ----------------
class RknnEngine:
    def __init__(self, model_path, core_mask: str = "0_1_2", verbose: bool = False):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"找不到 RKNN 模型: {self.model_path}")
        try:
            from rknnlite.api import RKNNLite
        except ImportError:
            raise RuntimeError(
                "未找到 rknnlite（from rknnlite.api import RKNNLite 失败）。\n"
                "板端请先安装 RKNN-Toolkit-Lite2:\n"
                "  pip install rknn_toolkit_lite2-<version>-cp<py>-linux_aarch64.whl\n"
                "  wheel 与 NPU 驱动版本需匹配 RK3588。") from None
        self._rknn = RKNNLite(verbose=verbose)
        ret = self._rknn.load_rknn(str(self.model_path))
        if ret != 0:
            raise RuntimeError(f"load_rknn 失败 ret={ret}: {self.model_path}")
        cm = self._resolve_core_mask(RKNNLite, core_mask)
        if cm is not None:
            ret = self._rknn.init_runtime(core_mask=cm)
        else:
            ret = self._rknn.init_runtime()
        if ret != 0:
            self._rknn.release()
            raise RuntimeError(f"init_runtime 失败 ret={ret} (core_mask={core_mask})")

    @staticmethod
    def _resolve_core_mask(cls, core_mask: str):
        attr = _CORE_MASK_ATTRS.get(str(core_mask).strip().lower())
        if attr is None:
            return None  # 不传 core_mask
        value = getattr(cls, attr, None)
        if value is None and attr == "NPU_CORE_AUTO":
            value = getattr(cls, "NPU_CORE_0_1_2", None)
        return int(value) if value is not None else None

    def inference(self, x_nhwc_uint8: np.ndarray) -> List[np.ndarray]:
        outputs = self._rknn.inference(inputs=[x_nhwc_uint8])
        if outputs is None:
            raise RuntimeError("rknn inference 返回 None")
        return [np.asarray(o, dtype=np.float32) for o in outputs]

    def release(self):
        try:
            self._rknn.release()
        except Exception:
            pass


class OnnxEngine:
    """PC 验证用 ONNX 后端（--onnx-model; 需 onnxruntime）。
    与 RknnEngine 接口一致: 输入 uint8 NHWC（内部转 float NCHW /255）。"""

    def __init__(self, model_path):
        try:
            import onnxruntime as ort
        except ImportError:
            raise RuntimeError("PC 验证模式需要 onnxruntime: pip install onnxruntime") from None
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"找不到 ONNX 模型: {model_path}")
        self.sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name

    def inference(self, x_nhwc_uint8: np.ndarray) -> List[np.ndarray]:
        img = x_nhwc_uint8[0].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        return [np.asarray(o, dtype=np.float32) for o in self.sess.run(None, {self.in_name: img})]

    def release(self):
        self.sess = None


# ---------------- 检测器 ----------------
class Int8Detector:
    """INT8 拆分版模型检测器。engine 可注入（测试用），默认 RknnEngine。"""

    def __init__(self, model_path=None, imgsz: int = 640, conf: float = 0.25,
                 iou: float = 0.7, max_det: int = 300, use_nms: bool = True,
                 class_agnostic_nms: bool = False, core_mask: str = "0_1_2",
                 verbose: bool = False, engine=None):
        self.imgsz = imgsz
        self.conf, self.iou, self.max_det = conf, iou, max_det
        self.use_nms, self.agnostic = use_nms, class_agnostic_nms
        self.engine = engine or RknnEngine(
            model_path if model_path else resolve_model_path(),
            core_mask=core_mask, verbose=verbose)
        self.last_timings = {}

    def warmup(self, n: int = 3):
        dummy = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        for _ in range(n):
            self._detect_raw(dummy)

    def _detect_raw(self, image_bgr):
        t0 = time.perf_counter()
        rgb, r, left, top = letterbox_np(image_bgr, self.imgsz)
        x = np.ascontiguousarray(rgb[None].astype(np.uint8))
        t1 = time.perf_counter()
        outs = self.engine.inference(x)
        t2 = time.perf_counter()
        out0 = assemble_split(outs)
        boxes, confs, cids = decode_predictions(
            out0, self.conf, self.iou, self.max_det, self.use_nms, self.agnostic)
        # 坐标从 640 输入尺度还原回原图尺度
        h, w = image_bgr.shape[:2]
        if len(boxes):
            boxes = (boxes - np.array([left, top, left, top], np.float32)) / r
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        t3 = time.perf_counter()
        self.last_timings = {
            "preprocess_ms": (t1 - t0) * 1e3, "inference_ms": (t2 - t1) * 1e3,
            "postprocess_ms": (t3 - t2) * 1e3, "total_ms": (t3 - t0) * 1e3,
        }
        return list(zip(boxes, confs, cids))

    def detect(self, image_bgr):
        return self._detect_raw(image_bgr)

    def release(self):
        self.engine.release()


# ---------------- 三种运行模式 ----------------
def _fmt_det(dets, names):
    lines = []
    for xyxy, conf, cid in dets:
        name = names[cid] if 0 <= cid < len(names) else str(cid)
        x1, y1, x2, y2 = xyxy
        lines.append(f"  {name} conf={conf:.3f} [{x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}]")
    return "\n".join(lines) if lines else "  (无检测目标)"


def _print_timings(t):
    print("耗时: 预处理 {:.2f} ms | 推理 {:.2f} ms | 后处理 {:.2f} ms | 合计 {:.2f} ms".format(
        t["preprocess_ms"], t["inference_ms"], t["postprocess_ms"], t["total_ms"]))


def run_single(det: Int8Detector, args):
    image = imread(args.source)
    if image is None:
        print(f"读取图片失败: {args.source}", file=sys.stderr)
        return 1
    dets = det.detect(image)
    src = Path(args.source)
    out = Path(args.output) if args.output else src.with_name(f"{src.stem}_result{src.suffix or '.jpg'}")
    annotated = draw_detections(image, dets, COCO_NAMES)
    if not imwrite(out, annotated):
        print(f"保存结果失败: {out}", file=sys.stderr)
        return 1
    print(f"\n检测到 {len(dets)} 个目标（conf>={args.conf}）:")
    print(_fmt_det(dets, COCO_NAMES))
    _print_timings(det.last_timings)
    print(f"结果图片: {out.resolve()}")
    if args.save_txt:
        h, w = image.shape[:2]
        txt = out.with_suffix(".txt")
        lines = [f"{cid} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f} {conf:.6f}"
                 for (x1, y1, x2, y2), conf, cid in dets]
        txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        print(f"标签文件: {txt}")
    if args.json:
        rec = {"image": str(src), "detections": [
            {"class_id": int(cid), "name": COCO_NAMES[cid] if cid < len(COCO_NAMES) else str(cid),
             "confidence": round(float(conf), 4),
             "xyxy": [round(float(v), 1) for v in xyxy]} for xyxy, conf, cid in dets],
               "timings_ms": {k: round(v, 3) for k, v in det.last_timings.items()}}
        Path(args.json).write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON: {args.json}")
    if args.show:
        cv2.imshow("YOLO26 INT8 RK3588", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def run_batch(det: Int8Detector, args):
    src_dir = Path(args.source)
    imgs = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not imgs:
        print(f"目录中无图片: {src_dir}", file=sys.stderr)
        return 1
    out_dir = Path(args.output_dir) if args.output_dir else src_dir / "results_int8"
    out_dir.mkdir(parents=True, exist_ok=True)
    records, total_dets, t0 = [], 0, time.time()
    for i, p in enumerate(imgs):
        image = imread(p)
        if image is None:
            print(f"  [skip] 读取失败: {p.name}")
            continue
        dets = det.detect(image)
        total_dets += len(dets)
        annotated = draw_detections(image, dets, COCO_NAMES)
        imwrite(out_dir / f"{p.stem}_result{p.suffix or '.jpg'}", annotated)
        records.append({"image": p.name, "n_detections": len(dets),
                        "detections": [{"class_id": int(c), "confidence": round(float(s), 4),
                                        "xyxy": [round(float(v), 1) for v in b]}
                                       for b, s, c in dets]})
        if (i + 1) % 10 == 0 or i + 1 == len(imgs):
            print(f"  ... {i+1}/{len(imgs)}")
    elapsed = time.time() - t0
    json_path = out_dir / "detections.json"
    json_path.write_text(json.dumps({"source": str(src_dir), "n_images": len(records),
                                     "total_detections": total_dets, "records": records},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n批量完成: {len(records)} 张, 共 {total_dets} 个检测框, "
          f"耗时 {elapsed:.1f}s (平均 {elapsed/max(len(records),1)*1e3:.0f} ms/张)")
    print(f"结果目录: {out_dir.resolve()}  (含 detections.json)")
    return 0


def run_camera(det: Int8Detector, args):
    show = is_display_available() if args.show is None else args.show
    det.warmup(3)
    source = parse_video_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        det.release()
        print(f"无法打开视频源: {args.source!r}（检查设备索引/路径/权限）", file=sys.stderr)
        return 1
    if args.width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    writer = None
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save_video, fourcc, 25.0,
                                 (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                  int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
    frame_count, total_dets = 0, 0
    loop_times = deque(maxlen=60)
    start = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if isinstance(source, int):
                    print("读取帧失败，摄像头可能已断开", file=sys.stderr)
                break
            loop_start = time.perf_counter()
            dets = det.detect(frame)
            total_dets += len(dets)
            annotated = draw_detections(frame, dets, COCO_NAMES)
            frame_count += 1
            loop_times.append(time.perf_counter() - loop_start)
            fps = len(loop_times) / max(sum(loop_times), 1e-6)
            if writer is not None:
                writer.write(annotated)
            if show:
                cv2.putText(annotated, f"FPS {fps:.1f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.imshow("YOLO26 INT8 RK3588", annotated)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            elif args.print_every > 0 and frame_count % args.print_every == 0:
                t = det.last_timings
                print(f"frame={frame_count} fps={fps:.1f} dets={len(dets)} "
                      f"pre={t['preprocess_ms']:.1f}ms infer={t['inference_ms']:.1f}ms "
                      f"post={t['postprocess_ms']:.1f}ms")
            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    finally:
        elapsed = time.perf_counter() - start
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
        det.release()
    avg = frame_count / elapsed if elapsed > 0 else 0.0
    print(f"\n共处理 {frame_count} 帧, 平均 {avg:.2f} FPS, 累计 {total_dets} 个检测框")
    return 0


# ---------------- CLI ----------------
def parse_args():
    ap = argparse.ArgumentParser(
        description="YOLO26s INT8 RK3588 板端部署（单图/批量/摄像头，自动处理三输出拆分）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("source", help="图片路径 / 图片目录 / 摄像头索引 / 视频或 RTSP 地址")
    ap.add_argument("--model", default=None, help="RKNN 模型路径（默认自动解析，见脚本头注释）")
    ap.add_argument("--onnx-model", default=None,
                    help="PC 验证用 ONNX 模型（需 onnxruntime；替代 rknnlite，非 NPU 性能）")
    ap.add_argument("--imgsz", type=int, default=640, help="模型输入尺寸")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="置信度阈值（暗光场景建议 0.15~0.20）")
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU 阈值")
    ap.add_argument("--max-det", type=int, default=300, help="最多保留检测框数")
    ap.add_argument("--no-nms", action="store_true", help="关闭 NMS")
    ap.add_argument("--agnostic-nms", action="store_true", help="跨类别 NMS（默认类别感知）")
    ap.add_argument("--core-mask", default="0_1_2",
                    help="NPU 核: 0/1/2/0_1/0_1_2/auto")
    ap.add_argument("-o", "--output", default=None, help="单图结果保存路径（默认 <原名>_result.jpg）")
    ap.add_argument("--output-dir", default=None, help="批量结果目录（默认 <源目录>/results_int8）")
    ap.add_argument("--save-txt", action="store_true", help="单图: 同时保存 YOLO 格式标签")
    ap.add_argument("--json", default=None, help="单图: 检测结果 JSON 输出路径")
    ap.add_argument("--show", dest="show", action="store_true", help="显示画面/窗口")
    ap.add_argument("--no-show", dest="show", action="store_false", help="不显示（headless）")
    ap.set_defaults(show=None)
    ap.add_argument("--save-video", default=None, help="摄像头: 保存标注视频路径")
    ap.add_argument("--max-frames", type=int, default=0, help="摄像头: 最多处理帧数（0 不限）")
    ap.add_argument("--print-every", type=int, default=30, help="headless 时每 N 帧打印一次")
    ap.add_argument("--width", type=int, default=0, help="摄像头分辨率宽（0 不设置）")
    ap.add_argument("--height", type=int, default=0, help="摄像头分辨率高（0 不设置）")
    ap.add_argument("--quiet", action="store_true", help="静默加载日志")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    src = str(args.source)
    try:
        if args.onnx_model:
            engine = OnnxEngine(args.onnx_model)
            print("[info] --onnx-model: PC 验证模式（ORT CPU 推理，非板端 NPU 性能）")
        else:
            model = Path(args.model) if args.model else resolve_model_path()
            engine = RknnEngine(model, core_mask=args.core_mask, verbose=not args.quiet)
        det = Int8Detector(engine=engine, imgsz=args.imgsz, conf=args.conf,
                           iou=args.iou, max_det=args.max_det, use_nms=not args.no_nms,
                           class_agnostic_nms=args.agnostic_nms)
    except (FileNotFoundError, RuntimeError, ImportError) as e:
        print(f"模型加载失败: {e}", file=sys.stderr)
        return 1
    try:
        if os.path.isdir(src):
            return run_batch(det, args)
        if os.path.isfile(src):
            return run_single(det, args)
        if Path(src).suffix.lower() in IMG_EXTS:
            print(f"图片不存在: {src}\n（当前工作目录: {os.getcwd()}；请用图片的完整路径，"
                  f"或先 cd 到图片所在目录）", file=sys.stderr)
            return 1
        return run_camera(det, args)
    finally:
        det.release()


if __name__ == "__main__":
    sys.exit(main())