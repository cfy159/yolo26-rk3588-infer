# RKNN × ROS 双环境桥接方案（LubanCat RK3588 / Ubuntu 26.04）

## 问题背景

- 板子系统：**Ubuntu 26.04 (Resolute)**，系统 Python **3.14**，ROS 2 跑在 3.14 上
  （26.04 对应 ROS 2 **Lyrical Luth**，arm64 Tier 1，官方 Python 3.14）
- rknn-toolkit-lite2 **2.0.0** 的 whl 只有老版本 Python 的轮子（cp38~cp31x），
  官方至今没有 cp314 包，以后也不会有（rknn 包永远追着当时的 Python 发）
- 结论：**不要试图把 rknn 装进 3.14**，两个环境解耦，用进程间通信桥接

```
┌─────────────────────────────┐        ┌──────────────────────────────────┐
│ ROS 2 节点                   │        │ rknn_infer_service.py（常驻）     │
│ 系统 Python 3.14             │ socket │ rknn 虚拟环境（Python 3.10 等）    │
│ rclpy + numpy，无 cv2/rknn   │◄──────►│ rknn-toolkit-lite2 + cv2 + numpy  │
│ 订阅相机图像 → 发布标注图     │ 本地    │ YOLO26 NPU 推理 + 后处理           │
└─────────────────────────────┘        └──────────────────────────────────┘
```

## 文件

| 文件 | 运行环境 | 作用 |
|---|---|---|
| `rknn_infer_service.py` | rknn 虚拟环境 | 推理服务：收图像字节 → NPU 推理 → 返回检测框 + 标注图 |
| `rknn_bridge_node.py` | 系统 Python 3.14 + ROS | 桥接节点：订阅图像 → 转发服务 → 发布标注图 |
| `test_client.py` | rknn 虚拟环境 | 静态图片测试客户端，先验证服务再上 ROS |

## 一、准备 rknn 虚拟环境（板子上）

先看你的 whl 文件名里的 Python 标签，例如
`rknn_toolkit_lite2-2.0.0b0-cp310-cp310-manylinux_2_17_aarch64...whl` → 需要 Python **3.10**
（是 cp39 就建 3.9，以此类推；确认是 **aarch64** 版本，不是 x86_64）。

推荐用 uv 建环境（自动下载独立 CPython，不污染系统）：

```bash
# 安装 uv（aarch64）
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

# 建虚拟环境（版本与 whl 的 cpXX 一致，这里以 cp310 为例）
uv venv --python 3.10 ~/rknn_env

# 安装 lite2 whl + 依赖
# 注意：lite2 2.0.0 年代较早，numpy 建议锁 1.x，避免 numpy 2.x 兼容问题
uv pip install --python ~/rknn_env/bin/python \
    /path/to/rknn_toolkit_lite2-2.0.0*-aarch64.whl \
    "numpy<2" opencv-python-headless
```

没有 uv 也可以用 miniforge：`conda create -n rknn python=3.10` 后
`pip install <whl> "numpy<2" opencv-python-headless`。

验证：

```bash
~/rknn_env/bin/python -c "from rknnlite.api import RKNNLite; print('lite2 OK')"
```

## 二、准备模型

用 **与 lite2 同版本（2.0.0）的 rknn-toolkit2** 在 PC 上把模型转成
`target_platform='rk3588'` 的 `.rknn`（YOLO26 需按野火教程修改 ultralytics 输出结构后导出
ONNX，参考 lubancat_ai_manual_code 的 yolo26 章节），放到板子上，例如
`~/models/yolo26n_i8.rknn`。

版本一致性：转模型的 toolkit2、板端 `/usr/lib/librknnrt.so`、lite2 尽量同版本。
检查板端运行时版本：

```bash
strings /usr/lib/librknnrt.so | grep "librknnrt version"
cat /sys/kernel/debug/rknpu/version
```

若报 `Invalid RKNN model version`，从 [rknpu2 工程](https://github.com/airockchip/rknn-toolkit2/tree/master/rknpu2)
取 `runtime/Linux/librknn_api/aarch64/librknnrt.so`（2.0.0 对应版本）覆盖到 `/usr/lib/`，
`rknn_server` 覆盖到 `/usr/bin/` 后执行 `restart_rknn.sh`。

## 三、启动与验证

```bash
# 终端 1：启动推理服务（rknn 虚拟环境）
~/rknn_env/bin/python rknn_infer_service.py --model ~/models/yolo26n_i8.rknn

# 终端 2：静态图验证（rknn 虚拟环境）
~/rknn_env/bin/python test_client.py bus.jpg --save out.jpg
# 看到检测框 JSON 输出、out.jpg 正常 → 服务链路 OK

# 终端 3：ROS 节点（系统环境）
source /opt/ros/lyrical/setup.bash    # 按实际安装的发行版
sudo apt install python3-numpy        # Ubuntu 26.04 自带适配 3.14 的 numpy
python3 rknn_bridge_node.py --ros-args \
    -p image_topic:=/camera/image_raw
```

ROS 侧常用参数（`--ros-args -p 名字:=值`）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `image_topic` | `image_raw` | 输入图像 topic，也可用 `-r image_topic:=/xxx` 重映射 |
| `result_image_topic` | `rknn/detect/image` | 标注图输出（bgr8） |
| `publish_image` | true | 是否发布标注图 |
| `socket_path` | `/tmp/rknn_infer.sock` | 服务地址；跨机调试用 `tcp_addr:=127.0.0.1:50051` |
| `conf` / `iou` | 0.25 / 0.45 | 检测阈值 |
| `frame_id` | 空（沿用输入 header） | 输出图像 frame_id |

## 四、通信协议（如需自己写客户端）

大端 u32 长度前缀 + JSON：

```
请求: [u32 header_len][header JSON][图像原始字节 h*step]
      header = {"encoding":"bgr8|rgb8|mono8","width":W,"height":H,
                "step":每行字节数,"want_image":bool,"conf":f,"iou":f}
响应: [u32 json_len][响应 JSON][标注图原始字节(若有)]
      响应 = {"ok":true,"count":n,"detections":[{"cls","name","score","bbox":[x1,y1,x2,y2]}],
              "timing_ms":{...},"img":{"width","height","encoding","step","bytes"}}
```

图像字节按 `step` 对齐（兼容 ROS 图像的行列填充），服务内部处理 stride。

## 五、性能与扩展

- 野火实测 yolo26n INT8 在 LubanCat-4（RK3588S）单帧 NPU 推理约 **20ms**，
  加上预处理/后处理/传输，端到端 30~40ms，30fps 视频流没问题。
- 掉帧策略：桥接节点只保留最新一帧，推理慢时旧帧自然丢弃，不会堆积延迟。
- RK3588 有 3 个 NPU 核：单模型可用 `--core-mask 0/1/2` 绑核；
  多模型/更高吞吐可起多个服务实例（不同 `--unix-path`），节点侧多开几个桥接节点。
- 开机自启：把两个进程写成 systemd 服务（先服务后节点，节点自带断线重连）。

## 六、常见问题

| 现象 | 原因 / 解决 |
|---|---|
| `Connection refused` / socket 文件不存在 | 服务没启动或 `socket_path` 不一致；`ls -l /tmp/rknn_infer.sock` |
| 加载模型失败 ret!=0 | 模型不是 rk3588 平台，或 toolkit2 与 lite2/librknnrt 版本不匹配 |
| `Invalid RKNN model version` | 版本不匹配，见「二、版本一致性」，换 librknnrt.so 或重转模型 |
| `np.float` 等 numpy 报错 | numpy 2.x 与老版 lite2 不兼容，venv 里换 `"numpy<2"` |
| 收不到图像 / 图像空白 | 检查相机 QoS（节点用 best_effort 订阅，兼容 reliable 发布方）；`ros2 topic hz /camera/image_raw` |
| 首帧特别慢 | 正常，NPU 首次加载模型有预热开销 |
| 检测结果错位/乱 | 确认模型输入尺寸（`--input-size`）与转换时一致（YOLO26 默认 640） |

## 参考

- 野火 LubanCat AI 教程（Toolkit2 / Lite2 / YOLO26 章节）：
  https://doc.embedfire.com/linux/rk356x/Ai/zh/latest/lubancat_ai/env/toolkit2.html
- 官方仓库：https://github.com/airockchip/rknn-toolkit2
- 配套例程：https://gitee.com/LubanCat/lubancat_ai_manual_code
- ROS 2 Lyrical 平台支持表（Ubuntu 26.04 / Python 3.14）：
  https://github.com/ros2/ros2_documentation/blob/rolling/source/Releases/lyrical/supported-platforms.rst
