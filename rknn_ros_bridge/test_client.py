#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_client.py — 给推理服务发一张静态图片做验证（在 rknn 虚拟环境中运行，需要 cv2）

先确认服务和 NPU 正常，再接 ROS，便于隔离定位问题：
  1) python3 rknn_infer_service.py --model yolo26n_i8.rknn   # 终端1
  2) python3 test_client.py bus.jpg --save out.jpg           # 终端2，查看 out.jpg
"""

import argparse
import json
import socket
import struct
import sys

import cv2
import numpy as np


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(65536, n - len(buf)))
        if not chunk:
            raise ConnectionError(f'服务连接关闭 ({len(buf)}/{n} 字节)')
        buf.extend(chunk)
    return bytes(buf)


def main():
    ap = argparse.ArgumentParser(description='向 rknn 推理服务发送单张图片测试')
    ap.add_argument('image', help='测试图片路径')
    ap.add_argument('--socket', default='/tmp/rknn_infer.sock')
    ap.add_argument('--tcp', default='', help='非空则用 TCP，如 127.0.0.1:50051')
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--iou', type=float, default=0.45)
    ap.add_argument('--save', default='out.jpg', help='标注图保存路径（--no-image 时忽略）')
    ap.add_argument('--no-image', action='store_true')
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f'无法读取图片: {args.image}')
    h, w = img.shape[:2]
    header = {
        'encoding': 'bgr8', 'width': w, 'height': h, 'step': w * 3,
        'want_image': not args.no_image, 'conf': args.conf, 'iou': args.iou,
    }
    hj = json.dumps(header).encode('utf-8')
    payload = struct.pack('>I', len(hj)) + hj + np.ascontiguousarray(img).tobytes()

    if args.tcp:
        host, port = args.tcp.rsplit(':', 1)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.connect((host, int(port)))
    else:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(args.socket)
    sock.settimeout(15.0)

    try:
        sock.sendall(payload)
        n = struct.unpack('>I', recv_exact(sock, 4))[0]
        resp = json.loads(recv_exact(sock, n).decode('utf-8'))
        if not resp.get('ok'):
            sys.exit(f'服务返回错误: {resp.get("error")}')
        print(json.dumps(resp, ensure_ascii=False, indent=2))
        img_info = resp.get('img')
        if img_info:
            raw = recv_exact(sock, int(img_info['bytes']))
            vis = np.frombuffer(raw, dtype=np.uint8).reshape(
                img_info['height'], img_info['width'], 3)
            cv2.imwrite(args.save, vis)
            print(f'标注图已保存: {args.save}')
    finally:
        sock.close()


if __name__ == '__main__':
    main()
