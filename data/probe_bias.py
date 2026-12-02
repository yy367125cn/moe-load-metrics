# -*- coding: utf-8 -*-
#
# ⚠️ 依赖说明：本脚本 import train / config / moe / session_ckpt ——
#    这四个文件**不在本发布包内**（本包是分析包）。要运行它，
#    需把仓库根（含上述四个文件）加入 sys.path，并设 PROBE_CKPT。
#    没有这些依赖时会以 ModuleNotFoundError 退出，属预期行为。
#
"""probe_bias.py — 裁决「SBER 为什么翻不动 top-k」

从 ckpt 加载模型 -> 对第 LAYER 层手工设 bias -> 跑 1 个 batch ->
打印该层 top-k 的成员计数 / 组合数 / 活跃专家数。

设计要点：不只测「真实方向 ±0.2」，还扫 +0.4 / +1.0 / +2.0，
从而直接回答「需要多大 bias 才能翻」，而不是只回答「0.2 翻不翻」。
"""
import os, sys
import torch
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE) if os.path.basename(_HERE) == "data" else _HERE
sys.path.insert(0, _ROOT)
import train as T
from config import solve
from moe import MoELayer, set_router_mode
from session_ckpt import CheckpointManager

CKPT = os.environ.get("PROBE_CKPT")
if not CKPT:
    sys.exit("[probe] 缺少 PROBE_CKPT：请指向你的 130 步 base ckpt 目录（含 meta 的 ckpt 根）")
LAYER = int(os.environ.get('PROBE_LAYER', '13'))
DATA = os.path.join(_ROOT, "data")
MB = 2

cfg = solve(1.2, 0.625, vocab=48000, top_k=2)
dev = torch.device('npu:0')
with torch.device(dev):
    model = T.MiniMoE(cfg)
model = model.to(torch.bfloat16)
n_rt = set_router_mode(model, 'sber')
print('[probe] router mode sber, layers=%d' % n_rt, flush=True)

cm = CheckpointManager(CKPT, keep=1)
step = cm.latest_step()
print('[probe] ckpt=%s step=%s' % (CKPT, step), flush=True)
cm.load_into(step, model=model, optimizer=None, verbose=False)

layers = [m for m in model.modules() if isinstance(m, MoELayer)]
router = layers[LAYER].router
print('[probe] 载入后 layer%d bias = %s' % (LAYER, [round(v, 4) for v in router.bias.tolist()]), flush=True)
print('[probe] bias dtype=%s device=%s' % (router.bias.dtype, router.bias.device), flush=True)


stream = T.build_token_stream(DATA, cfg)
x, y = stream.get_batch(0, MB, dev)
print('[probe] batch %s' % (tuple(x.shape),), flush=True)

def set_bias(vec):
    router.bias.copy_(torch.tensor(vec, dtype=router.bias.dtype, device=router.bias.device))

def stats(tag):
    with torch.no_grad():
        _, auxes = model(x)
    a = auxes[LAYER]
    idx = a['topk_idx'].detach().reshape(-1, a['topk_idx'].shape[-1]).cpu()
    cnt = torch.bincount(idx.reshape(-1), minlength=cfg.n_experts).tolist()
    top1 = torch.bincount(idx[:, 0], minlength=cfg.n_experts).tolist()
    nact = sum(1 for c in cnt if c > 0)
    combos = len(set(tuple(sorted(r)) for r in idx.tolist()))
    print('[%s] 活跃专家=%d 组合数=%d' % (tag, nact, combos), flush=True)
    print('    成员计数 %s' % cnt, flush=True)
    print('    top1直方 %s' % top1, flush=True)
    return cnt

set_bias([0.0] * cfg.n_experts)
base = stats('bias=0 基线')

for v in (0.2, 0.4, 1.0, 2.0):
    b = [0.0] * cfg.n_experts
    b[0] = v
    set_bias(b)
    stats('bias[0]=%+.1f' % v)

hot = sorted(range(cfg.n_experts), key=lambda i: -base[i])[:2]
b = [-0.2 if i in hot else 0.2 for i in range(cfg.n_experts)]
set_bias(b)
print('[probe] 热专家=%s' % (hot,), flush=True)
stats('真实方向 热-0.2冷+0.2')

for v in (0.4, 1.0):
    b = [-v if i in hot else v for i in range(cfg.n_experts)]
    set_bias(b)
    stats('真实方向 x%.0f' % (v / 0.2))

print('PROBE_DONE', flush=True)
