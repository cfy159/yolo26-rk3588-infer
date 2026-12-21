#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rknn_bridge_node.py — ROS 2 桥接节点（运行在系统 Python 3.14 / ROS 环境）

订阅图像 topic，把图像通过本地 socket 转发给 rknn_infer_service.py
（运行在 rknn 虚拟环境，Python 3.10 + rknn-toolkit-lite2），
接收检测框 JSON 与标注图，发布标注图像并打印检测结果。

本节点只依赖 rclpy + numpy，不需要 cv2，也不需要 rknn——
两个 Python 环境通过进程间通信解耦。

用法：
  source /opt/ros/<distro>/setup.bash
  python3 rknn_bridge_node.py --ros-args \
      -p image_topic:=/camera/image_raw \
      -p socket_path:=/tmp/rknn_infer.sock

参数：
  socket_path         推理服务 unix socket 路径（默认 /tmp/rknn_infer.sock）
  tcp_addr            非空时改用 TCP（如 127.0.0.1:50051），忽略 socket_path
  image_topic         输入图像 topic（默认 image_raw）
  result_image_topic  标注图输出 topic（默认 rknn/detect/image）
  publish_image       是否发布标注图（默认 true）
  want_image          是否向服务请求标注图（默认 true）
  frame_id            输出图像 frame_id，留空则沿用输入图像 header
  conf / iou          检测阈值（默认 0.25 / 0.45）
  log_period          检测日志节流周期（秒，默认 1.0）
  io_timeout          socket 超时（秒，默认 10.0）
"""

import json
import socket
import struct
import threading
import time

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


def ros_image_to_numpy(msg):
    """sensor_msgs/Image -> 连续 numpy 数组 (h,w) 或 (h,w,3)，支持 bgr8/rgb8/mono8"""
    enc = (msg.encoding or '').lower()
    if enc in ('bgr8', 'rgb8'):
        ch = 3
    elif enc in ('mono8', '8uc1'):
        ch = 1
    else:
        raise ValueError(f'不支持的图像编码: {msg.encoding}')
    h, w = int(msg.height), int(msg.width)
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    row_bytes = w * ch
    if buf.size < h * msg.step or msg.step < row_bytes:
        raise ValueError(f'图像数据与尺寸不符: step={msg.step}, {h}x{w}x{ch}, data={buf.size}')
    arr = buf.reshape(h, msg.step)[:, :row_bytes]
    arr = np.ascontiguousarray(arr)
    return arr.reshape(h, w, ch) if ch == 3 else arr.reshape(h, w)


class RknnBridgeNode(Node):

    def __init__(self):
        super().__init__('rknn_bridge')
        self.declare_parameter('socket_path', '/tmp/rknn_infer.sock')
        self.declare_parameter('tcp_addr', '')
        self.declare_parameter('image_topic', 'image_raw')
        self.declare_parameter('result_image_topic', 'rknn/detect/image')
        self.declare_parameter('publish_image', True)
        self.declare_parameter('want_image', True)
        self.declare_parameter('frame_id', '')
        self.declare_parameter('conf', 0.25)
        self.declare_parameter('iou', 0.45)
        self.declare_parameter('log_period', 1.0)
        self.declare_parameter('io_timeout', 10.0)

        g = lambda name: self.get_parameter(name).value  # noqa: E731
        self.socket_path = g('socket_path')
        self.tcp_addr = g('tcp_addr')
        self.frame_id_default = g('frame_id')
        self.conf = float(g('conf'))
        self.iou = float(g('iou'))
        self.want_image = bool(g('want_image'))
        self.log_period = float(g('log_period'))
        self.io_timeout = float(g('io_timeout'))

        # 相机图像常用 best_effort，订阅端用兼容的 QoS
        qos = QoSProfile(depth=1,
                         reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST)
        image_topic = g('image_topic')
        self._sub = self.create_subscription(Image, image_topic, self._image_cb, qos)
        self._pub = None
        if bool(g('publish_image')):
            self._pub = self.create_publisher(Image, g('result_image_topic'), qos)

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._pending = None          # 只保留最新一帧（旧帧自然丢弃，保证实时性）
        self._stop = threading.Event()
        self._sock = None
        self._last_log = 0.0

        endpoint = self.tcp_addr if self.tcp_addr else self.socket_path
        self.get_logger().info(
            f'订阅 {image_topic} -> 推理服务 {endpoint} -> 发布 {g("result_image_topic")}')
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    # ---------------- ROS 侧 ----------------

    def _image_cb(self, msg):
        if not msg.data:
            return
        try:
            arr = ros_image_to_numpy(msg)
        except ValueError as e:
            now = time.monotonic()
            if now - self._last_log > self.log_period:
                self._last_log = now
                self.get_logger().warn(f'跳过一帧图像: {e}')
            return
        h, w = arr.shape[:2]
        header = {
            'encoding': msg.encoding,
            'width': int(w),
            'height': int(h),
            'step': int(arr.strides[0]),
            'want_image': self.want_image,
            'conf': self.conf,
            'iou': self.iou,
        }
        hj = json.dumps(header).encode('utf-8')
        payload = struct.pack('>I', len(hj)) + hj + arr.tobytes()
        with self._cv:
            self._pending = (payload, msg.header)
            self._cv.notify_all()

    def _handle_resp(self, resp, img_bytes, header):
        if not resp.get('ok'):
            self.get_logger().warn(f'服务返回错误: {resp.get("error")}')
            return
        dets = resp.get('detections', [])
        now = time.monotonic()
        if now - self._last_log >= self.log_period:
            self._last_log = now
            brief = ', '.join(f"{d['name']}:{d['score']:.2f}" for d in dets[:5])
            total = resp.get('timing_ms', {}).get('total', 0.0)
            self.get_logger().info(f'{len(dets)} 个目标 [{brief}] 端到端 {total:.1f}ms')
        if self._pub is not None and img_bytes:
            img = resp['img']
            out = Image()
            out.header.frame_id = header.frame_id or self.frame_id_default
            out.header.stamp = header.stamp
            out.height = int(img['height'])
            out.width = int(img['width'])
            out.encoding = img['encoding']
            out.step = int(img['step'])
            out.is_bigendian = 0
            out.data = img_bytes
            self._pub.publish(out)

    # ---------------- 推理服务通信侧（工作线程） ----------------

    def _worker_loop(self):
        while not self._stop.is_set():
            with self._cv:
                while self._pending is None and not self._stop.is_set():
                    self._cv.wait(0.2)
                if self._pending is None:
                    continue
                payload, header = self._pending
                self._pending = None
            try:
                resp, img_bytes = self._request(payload)
                self._handle_resp(resp, img_bytes, header)
            except Exception as e:
                self._close_sock()
                self.get_logger().warn(f'推理服务请求失败: {e}（0.3s 后重试下一帧）')
                time.sleep(0.3)

    def _request(self, payload):
        if self._sock is None:
            if self.tcp_addr:
                host, port = self.tcp_addr.rsplit(':', 1)
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.connect((host, int(port)))
            else:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(self.socket_path)
            s.settimeout(self.io_timeout)
            self._sock = s
        try:
            self._sock.sendall(payload)
            n = struct.unpack('>I', self._recv_exact(4))[0]
            resp = json.loads(self._recv_exact(n).decode('utf-8'))
            img = resp.get('img')
            img_bytes = self._recv_exact(int(img['bytes'])) if img else b''
            return resp, img_bytes
        except Exception:
            self._close_sock()
            raise

    def _recv_exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(min(65536, n - len(buf)))
            if not chunk:
                raise ConnectionError(f'服务连接关闭 ({len(buf)}/{n} 字节)')
            buf.extend(chunk)
        return bytes(buf)

    def _close_sock(self):
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def stop_worker(self):
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        self._close_sock()


def main():
    rclpy.init()
    node = RknnBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_worker()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
