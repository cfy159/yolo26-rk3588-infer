# -*- coding: utf-8 -*-
"""YOLO26s 结构化通道剪枝（ONNX 图级手术）+ BN 重校准 + 一致性验证。

剪枝范围与比例（见 README「为什么这么剪」）：
  - 只剪 Conv 的输出通道（结构化），输入通道由生产者掩码自动传播；
  - 不剪: stem(model.0/1)、各块 cv1(split 源)、C2PSA/PSA 注意力内部、检测头 model.23、
    以及直接喂检测头的 P3/P4/P5 特征层输出(model.16/19/22 的 cv2)；
  - 边界层(聚合 cv2 / 独立 Conv / SPPF cv2 / C2PSA cv2)剪 25%~30%，
    块内部(bottleneck cv1 / C3 投影 cv2 / C3k 聚合 cv3 / SPPF cv1)剪 20%~25%；
  - 通道数 <32 的层不剪（太薄，剪了伤 NPU 效率与表达力）；保留通道数向下取 8 的倍数；
  - 层内按 score = 归一化(E 激活能量) × 归一化(U 下游读取权重) 选保留通道。

BN 重校准：ONNX 中 BN 已折叠进 Conv。剪枝改变了各 Conv 的输入分布，使折叠时用的
旧 BN 统计量(μ,σ)失配。做法：从 .pt 取未折叠的 W,b 与 BN(μ,σ,γ,β)，用最小二乘验证
折叠关系 W_onnx≈s⊙W_t、b_onnx≈s⊙b_t+t；在剪枝后图上跑校准集反解 pre-BN 激活 u，
得到新统计量 μ',σ'，再按 s'=γ/σ' 重新折叠写回权重。
"""
import json, os, re, sys, traceback
from collections import defaultdict

import numpy as np
import onnx
from onnx import numpy_helper, helper
import onnxruntime as ort

WORK = "/home/gx/yolo26_prune"
CALIB = "/home/gx/yolo26_calibration"
SUF = os.environ.get("PRUNE_SUFFIX", "")  # 多配比并行实验时隔离输出文件
ORIG_ONNX = f"{WORK}/yolo26s.onnx"
PT = f"{WORK}/yolo26s.pt"
RED = f"{WORK}/redundancy.json"
PRUNED_ONNX = f"{WORK}/yolo26s_pruned{SUF}.onnx"
REPORT = f"/mnt/d/Users/XueLi_G/Desktop/C_work/rk3588_修改/yolo26/_scratch/prune_report{SUF}.txt"

rep = []
def P(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    rep.append(line)

BOUND = [
    (r"^/model\.2/cv2/conv/Conv$", 0.25), (r"^/model\.3/conv/Conv$", 0.25),
    (r"^/model\.4/cv2/conv/Conv$", 0.30), (r"^/model\.5/conv/Conv$", 0.30),
    (r"^/model\.6/cv2/conv/Conv$", 0.30), (r"^/model\.7/conv/Conv$", 0.30),
    (r"^/model\.8/cv2/conv/Conv$", 0.30), (r"^/model\.9/cv2/conv/Conv$", 0.25),
    (r"^/model\.10/cv2/conv/Conv$", 0.25), (r"^/model\.13/cv2/conv/Conv$", 0.30),
    (r"^/model\.16/cv2/conv/Conv$", 0.0), (r"^/model\.17/conv/Conv$", 0.30),
    (r"^/model\.19/cv2/conv/Conv$", 0.0), (r"^/model\.20/conv/Conv$", 0.30),
    (r"^/model\.22/cv2/conv/Conv$", 0.0),
]
INTERNAL = [
    (r"^/model\.4/m\.0/cv1/conv/Conv$", 0.25),
    (r"^/model\.(?:6|8|13|16|19)/m\.0/cv2/conv/Conv$", 0.20),
    (r"^/model\.(?:6|8|13|16|19)/m\.0/cv3/conv/Conv$", 0.20),
    (r"^/model\.(?:6|8|13|16|19)/m\.0/m/m\.\d+/cv1/conv/Conv$", 0.25),
    (r"^/model\.22/m\.0/m\.0\.0/cv1/conv/Conv$", 0.25),
    (r"^/model\.9/cv1/conv/Conv$", 0.25),
]
# 配比缩放旋钮: PRUNE_R_SCALE=0.4 表示所有剪枝比例打 4 折(无微调时降配比保精度)
R_SCALE = float(os.environ.get("PRUNE_R_SCALE", "1.0"))

def policy_ratio(name):
    for pat, r in BOUND + INTERNAL:
        if re.match(pat, name):
            return r * R_SCALE
    return 0.0

# 残差耦合: SPPF(model.9) 带恒等残差 Add(out = cv2_act(...) + model.8 输出),
# 两路通道数必须一致 => model.9/cv2 的保留掩码直接复制 model.8 输出的掩码
COUPLE = {"/model.9/cv2/conv/Conv": "/model.8/cv2/act/Mul_output_0"}

def round8_down(x):
    return max(0, (int(x) // 8) * 8)

def load_images(paths, limit=None):
    import cv2
    xs = []
    for p in paths[:limit] if limit else paths:
        img = cv2.imread(p)
        if img is None:
            continue
        xs.append(img.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
    return xs

def extended_session(model, extra_outputs):
    m2 = onnx.load_from_string(model.SerializeToString())
    for name in extra_outputs:
        m2.graph.output.append(helper.ValueInfoProto(name=name))
    sess = ort.InferenceSession(m2.SerializeToString(), providers=["CPUExecutionProvider"])
    return sess, [o.name for o in sess.get_outputs()]

def nms_simple(boxes, scores, iou, cls):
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
        same = cls[order] == cls[i]
        iou_v = np.where(same, inter / (ai + aj - inter + 1e-9), 0.0)
        order = order[iou_v <= iou]
    return np.asarray(keep, dtype=int)

def decode(out0, conf=0.25, iou=0.7, maxdet=300):
    p = out0[0].T  # (8400, 84)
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
    # 类别偏移 NMS
    shifted = bb + (cid.astype(np.float32) * 7680)[:, None]
    k = nms_simple(shifted, confs, iou, cid)
    return bb[k], confs[k], cid[k]

def main():
    red = json.load(open(RED))
    layers = red["layers"]
    m = onnx.load(ORIG_ONNX)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    arrs = {k: numpy_helper.to_array(v) for k, v in inits.items()}
    conv_nodes = [n for n in g.node if n.op_type == "Conv"]

    # ---------- 1) 掩码传播 + 手术 ----------
    # masks: 张量名 -> 保留通道索引序列(对原始通道的下标, 升序) 或 None(语义已断/不剪区)
    masks = {"images": np.arange(3)}
    in_masks = {}  # conv 节点名 -> 输入通道保留索引(仅记录被剪输入的情形, 分组卷积不记)
    keep_info = {}
    for n in g.node:  # ONNX 节点已拓扑有序
        op = n.op_type
        if op == "Conv":
            W = arrs[n.input[1]]
            attrs_c = {a.name: a for a in n.attribute}
            grp = attrs_c["group"].i if "group" in attrs_c else 1
            O = W.shape[0]
            I = W.shape[1] * grp  # 分组卷积的总输入通道
            in_kept = masks.get(n.input[0])
            if in_kept is not None:
                assert len(in_kept) <= I, f"{n.name}: 输入保留数 {len(in_kept)} > {I}"
            else:
                in_kept = np.arange(I)  # 注意力/头部区域: 不剪枝, 视为全保留
            if len(in_kept) < I:
                in_masks[n.name] = in_kept
            r = policy_ratio(n.name)
            if grp > 1:  # DW/分组卷积(头部/注意力): 不剪; 其输入也不能被剪(会破坏分组对应)
                r = 0.0
                assert len(in_kept) == I, f"{n.name}: 分组卷积输入被剪枝, 分组语义会被破坏"
            li = layers.get(n.name)
            if r > 0 and li is not None and O < 32:
                r = 0.0
            coupled = COUPLE.get(n.name)
            if coupled is not None:
                # 残差耦合层: 保留通道直接复用耦合源的保留索引
                kept = masks[coupled]
                assert len(kept) <= O, f"{n.name}: 耦合保留数 {len(kept)} > {O}"
            elif r > 0:
                E = np.asarray(li["E_per_ch"]); U = np.asarray(li["U_per_ch"])
                score = (E / (E.max() + 1e-12)) * (U / (U.max() + 1e-12))
                keep_n = min(O, max(round8_down(O * (1 - r)), 8))
                kept = np.sort(np.argsort(-score)[:keep_n])
            else:
                kept = np.arange(O)
            if len(kept) < O or not np.array_equal(in_kept, np.arange(I)):
                arrs[n.input[1]] = np.ascontiguousarray(W[kept][:, in_kept])
            if len(n.input) > 2 and n.input[2] in arrs and len(kept) < O:
                arrs[n.input[2]] = arrs[n.input[2]][kept]
            if len(kept) < O or not np.array_equal(in_kept, np.arange(I)):
                keep_info[n.name] = {"orig": int(O), "kept": int(len(kept)), "ratio": r,
                                     "in_kept": int(len(in_kept))}
            masks[n.output[0]] = kept
        elif op == "Add":
            m0, m1 = masks.get(n.input[0]), masks.get(n.input[1])
            if m0 is not None and m1 is not None:
                assert np.array_equal(m0, m1), f"{n.name}: Add 两分支保留索引不一致"
                masks[n.output[0]] = m0
            else:  # 一路是常量张量(如注意力 bias): 取数据侧掩码
                masks[n.output[0]] = m0 if m0 is not None else m1
        elif op == "Concat":
            segs = [masks.get(i) for i in n.input]
            if any(s is None for s in segs):  # 注意力区域: 掩码语义已断
                masks[n.output[0]] = None
            else:
                # 输出通道 = 各段顺序拼接: 第 i 段通道在输出中的位置需加累计偏移
                cum = 0
                parts = []
                for s in segs:
                    parts.append(s + cum)
                    cum += len(s)
                masks[n.output[0]] = np.concatenate(parts, axis=0)
        elif op == "Split":
            sp = None
            for a in n.attribute:
                if a.name == "split" and a.ints:
                    sp = list(a.ints)
            if sp is None and len(n.input) > 1 and n.input[1] in arrs:
                sp = [int(v) for v in arrs[n.input[1]].reshape(-1)]
            mask = masks.get(n.input[0])
            if mask is None:  # 注意力区域: 不剪枝
                for o in n.output:
                    masks[o] = None
                continue
            # split 源不剪枝(策略保证): 半支是全新张量, 通道从 0 重新编号
            if not np.array_equal(mask, np.arange(len(mask))):
                raise AssertionError(f"{n.name}: split 源被剪枝, 不支持")
            for j, o in enumerate(n.output):
                masks[o] = np.arange(sp[j])
        elif op in ("MaxPool", "Resize", "Sigmoid", "Transpose"):
            masks[n.output[0]] = masks.get(n.input[0])
        elif op == "Mul":
            m0, m1 = masks.get(n.input[0]), masks.get(n.input[1])
            masks[n.output[0]] = m0 if m0 is not None else m1
        else:
            # Reshape/Slice/MatMul/Softmax/Sub/Div: 头/注意力区域, 不剪枝;
            # 且 Reshape/MatMul 会重排通道语义, 掩码到此为止置 None
            for o in n.output:
                masks[o] = None
    # 写回 initializer
    for name, a in arrs.items():
        inits[name].CopyFrom(numpy_helper.from_array(a, name))
    onnx.checker.check_model(m)
    onnx.save(m, PRUNED_ONNX)
    onnx.save(m, f"{WORK}/yolo26s_surgery{SUF}.onnx")  # 手术基线(未重校准), 供逐层对比
    P(f"剪枝后 ONNX 已存: {PRUNED_ONNX}")
    P(f"被剪层数: {len(keep_info)}")
    with open(f"{WORK}/masks{SUF}.json", "w") as f:
        json.dump({k: (v.tolist() if v is not None else None) for k, v in masks.items()}, f)
    P(f"通道掩码 -> {WORK}/masks{SUF}.json ({sum(1 for v in masks.values() if v is not None)} 个张量)")

    if "--surgery-only" in sys.argv:
        P("surgery-only 模式: 跳过重校准与验证")
        return

    if "--no-refold" in sys.argv:
        P("no-refold 模式: 跳过 BN 重校准(剪枝模型=纯手术权重), 直接做检测级验证")
    else:
        # ---------- 2) BN 重校准 ----------
        import torch
        ck = torch.load(PT, map_location="cpu", weights_only=False)
        tmodel = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        sd = tmodel.state_dict()

        # ONNX Conv 节点 -> torch Conv 路径映射。
        # 注意: ONNX 节点名比 torch 模块路径多插入容器段(如 /model.6/m.0/m/m.0/cv1 vs model.6.m.0.m.0.cv1),
        # 不能按节点名猜; 但 Conv 节点的权重初始化器名 n.input[1] 就是精确的 torch 参数路径
        # (如 model.6.m.0.m.0.cv1.conv.weight), 直接用它。
        # 头部末端 6 个裸卷积(cv2.X.2/cv3.X.2, 初始化器 *.weight)无 BN, 不参与折叠/重校准。
        mo = onnx.load(ORIG_ONNX)
        inits_o = {i.name: numpy_helper.to_array(i) for i in mo.graph.initializer}
        oname2torch = {}  # 节点名 -> (torch 路径, 是否有 BN)
        n_fail = 0
        for n in conv_nodes:
            wi = n.input[1]
            if wi not in sd:
                n_fail += 1
                P(f"  [权重映射失败] {n.name}: 初始化器 {wi} 不在 state_dict")
                continue
            if wi.endswith(".conv.weight"):
                tn = wi[:-len(".conv.weight")]
                has_bn = f"{tn}.bn.running_mean" in sd
            else:
                tn = wi[:-len(".weight")]
                has_bn = False
            Wt = sd[wi]; Wo = inits_o.get(wi)
            assert tuple(Wt.shape) == tuple(Wo.shape), f"{n.name}: 形状 {Wo.shape} != torch {tuple(Wt.shape)}"
            oname2torch[n.name] = (tn, has_bn)
        P(f"权重映射: 成功 {len(oname2torch)}/{len(conv_nodes)} "
          f"(无 BN 裸卷积 {sum(1 for _, b in oname2torch.values() if not b)} 层)")
        assert n_fail == 0, "权重映射存在失败, 中止"

        # 验证折叠关系: 经验 s,t 只用于反解激活; 重折叠用理论 γ/σ'/β
        eps = 1e-5
        st_info = {}
        n_bias3 = 0
        for n in conv_nodes:
            mapped = oname2torch.get(n.name)
            if mapped is None:
                continue
            tn, has_bn = mapped
            if not has_bn:
                continue  # 头部裸卷积: 无 BN 折叠, 跳过重校准
            W_t = sd[f"{tn}.conv.weight"].numpy()
            b_t = sd.get(f"{tn}.conv.bias")
            b_t = b_t.numpy() if b_t is not None else np.zeros(W_t.shape[0])
            mu = sd[f"{tn}.bn.running_mean"].numpy()
            var = sd[f"{tn}.bn.running_var"].numpy()
            gam = sd[f"{tn}.bn.weight"].numpy()
            bet = sd[f"{tn}.bn.bias"].numpy()
            sigma = np.sqrt(var + eps)
            s_th = gam / sigma
            W_o = inits_o.get(n.input[1])
            if W_o is None:
                continue
            # 最小二乘拟合 s: W_o[c] ≈ s_c * W_t[c]
            num = (W_o * W_t).sum(axis=(1, 2, 3)); den = (W_t * W_t).sum(axis=(1, 2, 3)) + 1e-12
            s_fit = num / den
            resid = np.abs(W_o - s_fit[:, None, None, None] * W_t).max() / (np.abs(W_o).max() + 1e-12)
            b_o = inits_o.get(n.input[2]) if len(n.input) > 2 else None
            if b_o is not None:
                n_bias3 += 1
                t_fit = b_o - s_fit * b_t  # 经验: 由 ONNX bias 反解常数项(= β - s·μ)
            else:
                t_fit = bet - s_fit * mu
            st_info[n.output[0]] = dict(s=s_fit, t=t_fit, mu=mu, sigma=sigma, gam=gam, beta=bet,
                                        s_th=s_th, resid=float(resid), torch=tn, node=n.name,
                                        wnorm=np.sqrt(den))
        resids = [v["resid"] for v in st_info.values()]
        P(f"折叠验证: 层数={len(st_info)}/{len(conv_nodes)} (带bias输入 {n_bias3}) 最大相对残差={max(resids):.2e} (应 <1e-3)")
        wname, wv = max(st_info.items(), key=lambda kv: float(np.abs(kv[1]["s"] - kv[1]["s_th"]).max()))
        d = np.abs(wv["s"] - wv["s_th"]); ci = int(d.argmax())
        Wt_worst = sd[f"{wv['torch']}.conv.weight"].numpy()
        P(f"s vs γ/σ 最大偏差: {wv['node']} ch{ci} |Δ|={d[ci]:.2e} "
          f"(该通道 ||W_t||={np.linalg.norm(Wt_worst[ci]):.3e}; 权重近零通道的拟合噪声属预期)")

        # 在剪枝(未重校准)图上跑校准集, 反解 pre-BN 激活
        calib_paths = [l.strip() for l in open(f"{CALIB}/datasets.txt") if l.strip()]
        xs = load_images(calib_paths, limit=150)
        conv_outs = [n.output[0] for n in conv_nodes]
        sess, out_names = extended_session(onnx.load(PRUNED_ONNX), conv_outs)
        sum_u = defaultdict(lambda: None); sum_u2 = defaultdict(lambda: None); cnt_u = defaultdict(int)
        for x in xs:
            outs = sess.run(out_names, {"images": x})
            for name, o in zip(out_names, outs):
                if name not in st_info:
                    continue
                v = st_info[name]
                mk = masks.get(name)  # 保留通道索引; None(注意力/头部区域) => 全通道
                if mk is None:
                    mk = np.arange(len(v["s"]))
                t_k, s_k = v["t"][mk], v["s"][mk]
                u = (np.asarray(o, dtype=np.float64)[0] - t_k[:, None, None]) / s_k[:, None, None]
                mean = u.mean(axis=(1, 2)); sq = (u ** 2).mean(axis=(1, 2))
                sum_u[name] = mean if sum_u[name] is None else sum_u[name] + mean
                sum_u2[name] = sq if sum_u2[name] is None else sum_u2[name] + sq
                cnt_u[name] += 1
        # 原图(未剪枝)同样跑校准集反解 pre-BN 激活: 比例重校准需要 σ_o/μ_o(原图在校准集上的统计)。
        # 绝对重校准(直接用剪枝图统计 σ_p)会把 BN 适配到"校准集分布", 而校准集(暗光工作台,
        #   分布偏离 COCO 训练)会使零剪枝本应 no-op 的重校准也整体平移统计 -> 权重系统性放大 -> 饱和。
        # 比例法只把"剪枝引起的激活变化率"移植到训练统计上: σ_used = σ_export·(σ_p/σ_o)。
        sess_o, out_names_o = extended_session(onnx.load(ORIG_ONNX), conv_outs)
        sum_uo = defaultdict(lambda: None); sum_u2o = defaultdict(lambda: None); cnt_uo = defaultdict(int)
        for x in xs:
            outs = sess_o.run(out_names_o, {"images": x})
            for name, o in zip(out_names_o, outs):
                if name not in st_info:
                    continue
                v = st_info[name]
                mk_o = np.arange(len(v["s"]))  # 原图全通道
                t_k, s_k = v["t"][mk_o], v["s"][mk_o]
                u = (np.asarray(o, dtype=np.float64)[0] - t_k[:, None, None]) / s_k[:, None, None]
                mean = u.mean(axis=(1, 2)); sq = (u ** 2).mean(axis=(1, 2))
                sum_uo[name] = mean if sum_uo[name] is None else sum_uo[name] + mean
                sum_u2o[name] = sq if sum_u2o[name] is None else sum_u2o[name] + sq
                cnt_uo[name] += 1
        # 重新折叠: 新折叠尺度 s' = γ/σ'(经验新统计), 旧折叠尺度 s_e = 经验拟合 s。
        # 重校准比 r = s'/s_e。近死通道剪枝后 σ'≈0 => r 爆到 10^4, 若直接按 s' 重写权重,
        # 该通道权重放大上万倍, 全网溢出成 NaN。故把 r 限制在 [1/4, 4]:
        # 超限通道视为统计不可信, 保持原折叠(手术切片后的权重)不动。
        R_CLIP = 4.0
        n_refold = 0
        n_clipped_ch = 0
        r_stats = []
        node_by_out = {n.output[0]: n for n in conv_nodes}
        for tname, v in st_info.items():
            if cnt_u[tname] == 0:
                continue
            node = node_by_out[tname]
            tn = v["torch"]
            W_t = sd[f"{tn}.conv.weight"].numpy()
            b_t = sd.get(f"{tn}.conv.bias")
            b_t = b_t.numpy() if b_t is not None else np.zeros(W_t.shape[0])
            mu_p = sum_u[tname] / cnt_u[tname]
            var_p = np.maximum(sum_u2[tname] / cnt_u[tname] - mu_p ** 2, 1e-8)
            sig_p = np.sqrt(var_p)
            mk = masks.get(tname)
            if mk is None:
                mk = np.arange(len(v["s"]))
            # 原图(全通道)在校准集上的统计, 取保留通道位置 -> σ_o/μ_o
            mu_o_full = sum_uo[tname] / cnt_uo[tname]
            var_o_full = np.maximum(sum_u2o[tname] / cnt_uo[tname] - mu_o_full ** 2, 1e-8)
            sig_o = np.sqrt(var_o_full)[mk]
            mu_o = mu_o_full[mk]
            # 训练(导出时)统计: σ_export = γ/s_fit(s_fit=经验折叠尺度), μ_export = .pt running_mean
            s_e = v["s"][mk]
            sig_export = np.divide(v["gam"][mk], s_e, out=np.zeros_like(s_e), where=np.abs(s_e) > 1e-12)
            mu_export = v["mu"][mk]
            # 比例重校准: σ_used = σ_export·(σ_p/σ_o), μ_used = μ_export + (μ_p - μ_o)
            # 零剪枝时 σ_p=σ_o,μ_p=μ_o => σ_used=σ_export, s_new=s_fit, 严格 no-op;
            # 剪枝时只把"剪枝引起的激活变化率 ρ"移植到训练统计, 不适配校准集绝对分布(避免饱和)。
            rho = np.where(sig_o > 1e-8, sig_p / np.maximum(sig_o, 1e-8), 1.0)
            sig_used = sig_export * rho
            mu_used = mu_export + (mu_p - mu_o)
            ik = in_masks.get(node.name)  # 输入通道保留索引(仅被剪输入时存在)
            W_k = W_t[mk] if ik is None else W_t[mk][:, ik]
            b_k = b_t[mk]
            s_new = np.divide(v["gam"][mk], sig_used, out=np.ones_like(sig_used), where=sig_used > 1e-8)
            # s_e≈0 的退化通道: r 记 1(不重校准)
            r = np.divide(s_new, s_e, out=np.ones_like(s_new), where=np.abs(s_e) > 1e-12)
            r_dev = np.maximum(r, 1.0 / np.maximum(r, 1e-12))
            r_stats.append((float(r_dev.max()), node.name))
            clipped = (r < 1.0 / R_CLIP) | (r > R_CLIP)
            # 退化通道(||W_t||≈0, s 拟合噪声大)一律不重校准
            wn_k = v["wnorm"][mk]
            wmax = float(wn_k.max())
            clipped |= wn_k < 1e-3 * max(wmax, 1e-12)
            n_clipped_ch += int(clipped.sum())
            W_cur = np.asarray(arrs[node.input[1]], dtype=np.float64)  # 手术切片后的原折叠权重
            W_tgt = s_new[:, None, None, None] * W_k
            W_new = np.where(clipped[:, None, None, None], W_cur, W_tgt).astype(np.float32)
            inits[node.input[1]].CopyFrom(numpy_helper.from_array(W_new, node.input[1]))
            if len(node.input) > 2:
                b_cur = np.asarray(arrs[node.input[2]], dtype=np.float64)
                b_tgt = s_new * b_k + v["beta"][mk] - s_new * mu_used
                b_new = np.where(clipped, b_cur, b_tgt).astype(np.float32)
                inits[node.input[2]].CopyFrom(numpy_helper.from_array(b_new, node.input[2]))
            n_refold += 1
        r_stats.sort(reverse=True)
        onnx.checker.check_model(m)
        onnx.save(m, PRUNED_ONNX)
        P(f"BN 重校准完成: {n_refold}/{len(st_info)} 层; 超出 r 限[{1/R_CLIP},{R_CLIP}]保持原折叠的通道: {n_clipped_ch}")
        for dev, nm in r_stats[:5]:
            P(f"  重校准偏差最大层: {nm} r_dev={dev:.2f}")

    # ---------- 3) 验证: 原模型 vs 剪枝模型 ----------
    val_paths = json.load(open(f"{CALIB}/manifest.json"))["val"]
    xs_v = load_images(val_paths)
    so, _ = extended_session(onnx.load(ORIG_ONNX), [])
    sp, _ = extended_session(onnx.load(PRUNED_ONNX), [])

    def match(bo, lo, bp, lp):
        """对原模型每个框, 找剪枝模型同类别 IoU 最大的框; >=0.5 记匹配"""
        matched = 0; ious = []
        if not len(bo) or not len(bp):
            return matched, ious
        for i in range(len(bo)):
            best = -1.0
            for j in range(len(bp)):
                if lp[j] != lo[i]:
                    continue
                x1 = max(bo[i, 0], bp[j, 0]); x2 = min(bo[i, 2], bp[j, 2])
                y1 = max(bo[i, 1], bp[j, 1]); y2 = min(bo[i, 3], bp[j, 3])
                inter = max(0, x2 - x1) * max(0, y2 - y1)
                ai = (bo[i, 2] - bo[i, 0]) * (bo[i, 3] - bo[i, 1])
                aj = (bp[j, 2] - bp[j, 0]) * (bp[j, 3] - bp[j, 1])
                iou_v = inter / (ai + aj - inter + 1e-9)
                if iou_v > best:
                    best = iou_v
            if best >= 0.5:
                matched += 1; ious.append(best)
        return matched, ious

    CONF_LIST = (0.25, 0.10)
    res = {c: dict(matched=0, tot_o=0, iou=[], det_o=[], det_p=[], maxo=[], maxp=[]) for c in CONF_LIST}
    cos = []
    scor = []
    for x in xs_v:
        o0 = so.run(None, {"images": x})[0]
        p0 = sp.run(None, {"images": x})[0]
        a, b = o0.reshape(-1), p0.reshape(-1)
        cos.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
        sa = o0[0].T[:, 4:].max(1); sb = p0[0].T[:, 4:].max(1)
        if sa.std() > 1e-9 and sb.std() > 1e-9:
            scor.append(float(np.corrcoef(sa, sb)[0, 1]))
        maxo = float(o0[0].T[:, 4:].max()); maxp = float(p0[0].T[:, 4:].max())
        for c in CONF_LIST:
            r = res[c]
            bo, co, lo = decode(o0, c); bp, cp, lp = decode(p0, c)
            r["det_o"].append(len(bo)); r["det_p"].append(len(bp))
            r["maxo"].append(maxo); r["maxp"].append(maxp)
            mm, ii = match(bo, lo, bp, lp)
            r["matched"] += mm; r["tot_o"] += len(bo); r["iou"] += ii
    P("")
    P(f"验证集 {len(xs_v)} 张: output0 cosine mean={np.mean(cos):.6f} min={np.min(cos):.6f}")
    P(f"  每图最高分类分数 mean: 原模型={np.mean(res[0.25]['maxo']):.4f}, 剪枝模型={np.mean(res[0.25]['maxp']):.4f}")
    P(f"  anchor 最高分类分数相关系数 mean={np.mean(scor):.4f} min={np.min(scor):.4f}")
    for c in CONF_LIST:
        r = res[c]
        line = (f"  conf={c}: 检测数 原 mean={np.mean(r['det_o']):.2f} 剪枝 mean={np.mean(r['det_p']):.2f}; "
                f"IoU>=0.5 匹配率={r['matched']}/{r['tot_o']}={r['matched']/max(r['tot_o'],1)*100:.1f}%")
        if r["iou"]:
            line += f", 匹配框 IoU mean={np.mean(r['iou']):.4f}"
        P(line)
    # bus.jpg 并排对比图(左=原模型绿框, 右=剪枝模型红框, conf 0.15)
    import cv2, os
    bus = [p for p in val_paths if "bus" in os.path.basename(p).lower()]
    if bus:
        x = load_images([bus[0]])[0]
        o0 = so.run(None, {"images": x})[0]; p0 = sp.run(None, {"images": x})[0]
        img_o = cv2.imread(bus[0]).copy(); img_p = cv2.imread(bus[0]).copy()
        for b, cc, cl in zip(*decode(o0, 0.15)):
            cv2.rectangle(img_o, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 200, 0), 2)
        for b, cc, cl in zip(*decode(p0, 0.15)):
            cv2.rectangle(img_p, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 0, 255), 2)
        cv2.imwrite(f"{WORK}/bus_parity{SUF}.jpg", np.hstack([img_o, img_p]))
        P(f"bus.jpg 对比图 -> {WORK}/bus_parity{SUF}.jpg")
    with open(f"{WORK}/prune_summary{SUF}.json", "w") as f:
        json.dump({"keep_info": keep_info, "cos_mean": float(np.mean(cos)),
                   "match_rate": {str(c): res[c]["matched"] / max(res[c]["tot_o"], 1) for c in CONF_LIST},
                   "det_mean": {str(c): [float(np.mean(res[c]["det_o"])), float(np.mean(res[c]["det_p"]))] for c in CONF_LIST}},
                  f, indent=1)

try:
    main()
except Exception:
    P(traceback.format_exc())
with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(rep))
print("REPORT ->", REPORT)
