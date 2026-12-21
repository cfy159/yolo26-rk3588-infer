#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rknn_infer_service.py — RKNN YOLO26 板端推理服务（常驻进程）

运行环境：rknn 虚拟环境（Python 版本与 rknn-toolkit-lite2 的 whl 匹配，如 3.10）
依赖：rknn-toolkit-lite2、numpy、opencv-python-headless

作用：监听本地 socket，接收 ROS 节点（系统 Python 3.14）发来的原始图像字节，
执行 YOLO26 NPU 推理 + 后处理，返回检测框 JSON 和可选的标注图原始像素。
这样 RKNN 的 Python 环境和 ROS 的 Python 环境完全解耦，互不干扰。

协议（长度前缀 + JSON，大端 u32）：
  请求: [u32 header_len][header JSON(utf-8)][图像原始字节]
        header: {"encoding":"bgr8|rgb8|mono8", "width":W, "height":H,
                 "step":每行字节数, "want_image":bool, "conf":float, "iou":float}
  响应: [u32 json_len][响应 JSON(utf-8)][标注图原始字节(若 want_image)]
        响应 JSON 中 "img" 字段给出标注图的 width/height/encoding/step/bytes

用法示例：
  python3 rknn_infer_service.py --model ./model/yolo26n_i8.rknn
  python3 rknn_infer_service.py --model yolo26n_i8.rknn --transport tcp --tcp-addr 127.0.0.1:50051
"""

import argparse
import json
import logging
import os
import signal
import socket
import struct
import sys
import threading
import time
from socketserver import BaseRequestHandler, ThreadingTCPServer, ThreadingUnixStreamServer

import numpy as np

try:
    import cv2
except ImportError:
    print('缺少 opencv：请在 rknn 虚拟环境中执行 pip install opencv-python-headless', file=sys.stderr)
    sys.exit(1)

try:
    from rknnlite.api import RKNNLite
except ImportError:
    print(
        '无法导入 rknnlite：请用安装了 rknn-toolkit-lite2 的虚拟环境中的 python 运行本脚本。\n'
        '注意：whl 与 Python 版本绑定（看文件名里的 cpXX），虚拟环境的 Python 版本必须一致。',
        file=sys.stderr,
    )
    raise

# COCO-80 类别名（yolo26 官方预训练模型）。自训练模型请用 --labels 指定。
COCO_80 = (
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


def letterbox(im, new_shape=(640, 640), color=(114, 114, 114)):
    """等比缩放 + 填充到 new_shape，返回 (图像, 缩放比, (左填充, 上填充))"""
    shape = im.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, (dw, dh)


def nms(boxes, scores, thresh):
    """标准贪心 NMS，boxes 为 (N,4) xyxy"""
    x = boxes[:, 0]
    y = boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    areas = w * h
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x[i], x[order[1:]])
        yy1 = np.maximum(y[i], y[order[1:]])
        xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
        yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])
        w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
        h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
        inter = w1 * h1
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return np.array(keep, dtype=np.int64)


def yolo26_postprocess(outputs, nc, conf_th, iou_th, input_size, img_w, img_h, names, lb_info):
    """
    YOLO26（无 DFL、导出时已对 cls 做 sigmoid）后处理。
    模型输出 3 个 tensor：(1, 4+nc, 80, 80) / (1, 4+nc, 40, 40) / (1, 4+nc, 20, 20)，
    通道含义：前 4 通道为距网格中心的 l/t/r/b 距离（stride 单位），后 nc 通道为类别置信度。
    自动兼容 NCHW / NHWC 两种输出排布。
    """
    r, (dx, dy) = lb_info
    detections = []
    for out in outputs:
        arr = np.asarray(out)
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 3:
            raise ValueError(f'模型输出维度异常: {arr.shape}')
        if arr.shape[-1] == 4 + nc:
            a = arr                      # 已是 HWC
        elif arr.shape[0] == 4 + nc:
            a = arr.transpose(1, 2, 0)   # CHW -> HWC
        else:
            raise ValueError(
                f'输出 {arr.shape} 无法识别通道轴，期望通道数 4+{nc}={4 + nc}')
        gh, gw = a.shape[:2]
        stride = input_size // gh        # 8 / 16 / 32
        l, t, rr, b = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
        scores = a[..., 4:]
        conf = scores.max(axis=-1)
        cls = scores.argmax(axis=-1)
        ys, xs = np.nonzero(conf >= conf_th)
        if xs.size == 0:
            continue
        gx = xs.astype(np.float32) + 0.5
        gy = ys.astype(np.float32) + 0.5
        lsel, tsel, rsel, bsel = l[ys, xs], t[ys, xs], rr[ys, xs], b[ys, xs]
        cx = (gx - lsel) * stride
        cy = (gy - tsel) * stride
        bw = (lsel + rsel) * stride
        bh = (tsel + bsel) * stride
        boxes = np.stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), axis=1)
        cscore = conf[ys, xs]
        ccls = cls[ys, xs]
        # 按类别做 NMS
        for c in np.unique(ccls):
            m = ccls == c
            keep = nms(boxes[m], cscore[m], iou_th)
            for k in keep:
                x1, y1, x2, y2 = boxes[m][k]
                # 去除 letterbox 影响，映射回原图坐标
                x1 = min(max((x1 - dx) / r, 0.0), img_w - 1)
                x2 = min(max((x2 - dx) / r, 0.0), img_w - 1)
                y1 = min(max((y1 - dy) / r, 0.0), img_h - 1)
                y2 = min(max((y2 - dy) / r, 0.0), img_h - 1)
                cid = int(c)
                detections.append({
                    'cls': cid,
                    'name': names[cid] if cid < len(names) else str(cid),
                    'score': round(float(cscore[m][k]), 4),
                    'bbox': [round(float(x1), 1), round(float(y1), 1),
                             round(float(x2), 1), round(float(y2), 1)],
                })
    detections.sort(key=lambda d: d['score'], reverse=True)
    return detections


class InferContext:
    """持有模型与配置，供 socket handler 调用"""

    def __init__(self, args, names, nc):
        self.args = args
        self.names = names
        self.nc = nc
        self.lock = threading.Lock()
        self.model = None

    def load_model(self):
        if not os.path.isfile(self.args.model):
            raise RuntimeError(f'模型文件不存在: {self.args.model}')
        self.model = RKNNLite()
        ret = self.model.load_rknn(self.args.model)
        if ret != 0:
            raise RuntimeError(
                f'加载模型失败 ret={ret}：请确认模型是 target_platform=rk3588 转换的，'
                f'且转换所用 toolkit2 版本与板端 lite2/librknnrt 版本兼容')
        core_map = {
            'auto': getattr(RKNNLite, 'NPU_CORE_AUTO', None),
            '0': getattr(RKNNLite, 'NPU_CORE_0', None),
            '1': getattr(RKNNLite, 'NPU_CORE_1', None),
            '2': getattr(RKNNLite, 'NPU_CORE_2', None),
        }
        core = core_map[self.args.core_mask]
        try:
            if core is None:
                ret = self.model.init_runtime()
            else:
                ret = self.model.init_runtime(core_mask=core)
        except TypeError:
            # 老版本 lite2 可能不支持 core_mask 参数
            ret = self.model.init_runtime()
        if ret != 0:
            raise RuntimeError(f'init_runtime 失败 ret={ret}（NPU 驱动是否正常？dmesg | grep rknpu）')

    def process(self, header, img_buf):
        """处理一次请求，返回 (响应dict, 标注图原始字节)"""
        args = self.args
        enc = header['encoding']
        w = int(header['width'])
        h = int(header['height'])
        step = int(header['step'])
        want_image = bool(header.get('want_image', args.draw))
        conf = float(header.get('conf', args.conf))
        iou = float(header.get('iou', args.iou))
        ch = 1 if enc in ('mono8', '8UC1') else 3

        need = h * step
        if len(img_buf) < need:
            raise ValueError(f'图像字节不足: 收到 {len(img_buf)}, 期望 {need}')
        arr = np.frombuffer(img_buf[:need], dtype=np.uint8).reshape(h, step)[:, :w * ch]
        arr = np.ascontiguousarray(arr)
        arr = arr.reshape(h, w, ch) if ch == 3 else arr.reshape(h, w)

        t0 = time.perf_counter()
        if enc == 'bgr8':
            rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        elif enc == 'rgb8':
            rgb = arr
        else:
            rgb = cv2.cvtColor(arr.reshape(h, w, 1), cv2.COLOR_GRAY2RGB)
        lb_img, r, (dx, dy) = letterbox(rgb, (args.input_size, args.input_size))
        prep_ms = (time.perf_counter() - t0) * 1000

        # 与官方 lite2 例程一致：直接喂 NHWC uint8 图，
        # 归一化由模型转换时设置的 mean/std 在 rknn 内部完成
        inp = lb_img[np.newaxis, ...]
        with self.lock:
            t1 = time.perf_counter()
            outputs = self.model.inference(inputs=[inp])
            infer_ms = (time.perf_counter() - t1) * 1000
        if not outputs:
            raise RuntimeError('模型无输出')
        dets = yolo26_postprocess(
            outputs, self.nc, conf, iou, args.input_size, w, h, self.names, (r, (dx, dy)))

        img_bytes = b''
        if want_image:
            vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            for d in dets:
                x1, y1, x2, y2 = (int(v) for v in d['bbox'])
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(vis, f"{d['name']} {d['score']:.2f}",
                            (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            img_bytes = np.ascontiguousarray(vis).tobytes()

        resp = {
            'ok': True,
            'count': len(dets),
            'detections': dets,
            'timing_ms': {
                'preprocess': round(prep_ms, 2),
                'infer': round(infer_ms, 2),
                'total': round((time.perf_counter() - t0) * 1000, 2),
            },
            'model': os.path.basename(args.model),
        }
        if want_image:
            resp['img'] = {'width': w, 'height': h, 'encoding': 'bgr8',
                           'step': w * 3, 'bytes': len(img_bytes)}
        return resp, img_bytes


def _recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(min(65536, n - len(buf)))
        if not chunk:
            raise ConnectionError(f'连接过早关闭 ({len(buf)}/{n} 字节)')
        buf.extend(chunk)
    return bytes(buf)


def make_handler(ctx):
    class Handler(BaseRequestHandler):
        def handle(self):
            peer = str(self.client_address)
            logging.info('客户端接入: %s', peer)
            try:
                while True:
                    try:
                        hdr = _recv_exact(self.request, 4)
                    except ConnectionError:
                        break  # 客户端正常断开
                    hlen = struct.unpack('>I', hdr)[0]
                    if not 0 < hlen <= (1 << 20):
                        raise ValueError(f'非法 header 长度 {hlen}')
                    header = json.loads(_recv_exact(self.request, hlen).decode('utf-8'))
                    img_buf = _recv_exact(self.request, int(header['height']) * int(header['step']))
                    try:
                        resp, img_bytes = ctx.process(header, img_buf)
                    except Exception as e:
                        logging.exception('推理失败')
                        resp, img_bytes = {'ok': False, 'error': str(e)}, b''
                    body = json.dumps(resp, ensure_ascii=False).encode('utf-8')
                    self.request.sendall(struct.pack('>I', len(body)) + body + img_bytes)
                    if resp.get('ok'):
                        tm = resp['timing_ms']
                        logging.info('%s -> %d 个目标, 总耗时 %.1fms (NPU %.1fms)',
                                     peer, resp['count'], tm['total'], tm['infer'])
                    else:
                        logging.warning('请求失败: %s', resp.get('error'))
            except (ConnectionError, ValueError, json.JSONDecodeError, struct.error) as e:
                logging.info('客户端 %s 断开: %s', peer, e)
            except Exception:
                logging.exception('客户端 %s 处理异常', peer)
            finally:
                logging.info('客户端关闭: %s', peer)
    return Handler


class _UnixServer(ThreadingUnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


class _TcpServer(ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser(description='RKNN YOLO26 板端推理服务')
    ap.add_argument('--model', required=True, help='.rknn 模型路径（rk3588 平台转换）')
    ap.add_argument('--transport', choices=['unix', 'tcp'], default='unix')
    ap.add_argument('--unix-path', default='/tmp/rknn_infer.sock')
    ap.add_argument('--tcp-addr', default='127.0.0.1:50051')
    ap.add_argument('--input-size', type=int, default=640)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--iou', type=float, default=0.45)
    ap.add_argument('--core-mask', choices=['auto', '0', '1', '2'], default='auto',
                    help='NPU 核心（RK3588 有 3 核，auto 由驱动调度）')
    ap.add_argument('--labels', default='', help='类别名文件（每行一个），默认 COCO-80')
    ap.add_argument('--nc', type=int, default=0, help='类别数（0=取 labels 长度）')
    ap.add_argument('--no-draw', dest='draw', action='store_false', help='不返回标注图')
    ap.set_defaults(draw=True)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

    names = COCO_80
    if args.labels:
        with open(args.labels, 'r', encoding='utf-8') as f:
            names = [line.strip() for line in f if line.strip()]
    nc = args.nc if args.nc > 0 else len(names)

    ctx = InferContext(args, names, nc)
    ctx.load_model()
    try:
        logging.info('rknn sdk version: %s', RKNNLite.get_sdk_version())
    except Exception:
        pass
    logging.info('模型加载完成: %s (nc=%d, input=%d)', args.model, nc, args.input_size)

    if args.transport == 'unix':
        if os.path.exists(args.unix_path):
            os.unlink(args.unix_path)
        srv = _UnixServer(args.unix_path, make_handler(ctx))
        endpoint = args.unix_path
    else:
        host, port = args.tcp_addr.rsplit(':', 1)
        srv = _TcpServer((host, int(port)), make_handler(ctx))
        endpoint = args.tcp_addr
    logging.info('推理服务监听 %s://%s', args.transport, endpoint)

    def _do_shutdown():
        srv.shutdown()
        try:
            ctx.model.release()
        except Exception:
            pass
        if args.transport == 'unix' and os.path.exists(args.unix_path):
            os.unlink(args.unix_path)
        logging.info('服务已退出')

    def _sig(*_):
        # 信号处理函数里不能直接调用 shutdown()（会死锁），放到独立线程
        threading.Thread(target=_do_shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    try:
        srv.serve_forever()
    finally:
        _do_shutdown()


if __name__ == '__main__':
    main()
