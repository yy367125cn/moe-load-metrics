# -*- coding: utf-8 -*-
#
# ⚠️ 依赖说明：本脚本 import train / config / moe / session_ckpt ——
#    这四个文件**不在本发布包内**（本包是分析包）。要运行它，
#    需把仓库根（含上述四个文件）加入 sys.path，并设 PROBE_CKPT。
#    没有这些依赖时会以 ModuleNotFoundError 退出，属预期行为。
#
"""probe2_margin.py — 精确测「翻动 top-2 需要多大 bias 差」

之前测的 margin = rank2 - rank3，但那是错的判据：
要让某个非活跃专家顶掉 rank2，需要它超过 rank2，
即 rank2 - rank_k（k=3..8）里的最小值，而不是只看 rank3。

本脚本对每层算：
  need = min_{k=3..8} (logit[rank2] - logit[rank_k])
  即「若把 rank2 压 -g、把该专家抬 +g，需要 2g > need」
输出 need 与所需的 gamma = need/2，并与 SBER 的 clip 上限 0.3 对比。
"""
import os, sys, json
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
DATA = os.path.join(_ROOT, "data")
MB = 2

cfg = solve(1.2, 0.625, vocab=48000, top_k=2)
dev = torch.device('npu:0')
with torch.device(dev):
    model = T.MiniMoE(cfg)
model = model.to(torch.bfloat16)
set_router_mode(model, 'none')
cm = CheckpointManager(CKPT, keep=1)
step = cm.latest_step()
cm.load_into(step, model=model, optimizer=None, verbose=False)
print('[p2] ckpt step', step, flush=True)


stream = T.build_token_stream(DATA, cfg)
x, y = stream.get_batch(0, MB, dev)

# hook 记录每层 logits
rec = {}
layers = [m for m in model.modules() if isinstance(m, MoELayer)]
for li, m in enumerate(layers):
    orig = m.router.forward
    def make(li, orig):
        def f(inp):
            out = orig(inp)
            rec[li] = out[0].detach().float()      # logits [B,T,E]
            return out
        return f
    m.router.forward = make(li, orig)

with torch.no_grad():
    model(x)

print('[p2] 层  rank2-rank3  min(rank2-rank_k,k>=3)  所需gamma  对比clip0.3', flush=True)
rows = []
for li in range(len(layers)):
    lg = rec[li].reshape(-1, cfg.n_experts)
    s, _ = torch.sort(lg, dim=-1, descending=True)   # [N, E]
    m23 = (s[:, 1] - s[:, 2]).median().item()
    gaps = [(s[:, 1] - s[:, k]).median().item() for k in range(2, cfg.n_experts)]
    need = min(gaps)
    gamma = need / 2.0
    rows.append((li, m23, need, gamma))
    flag = 'OK' if gamma <= 0.3 else ('x%.1f 不够' % (gamma / 0.3))
    print('[p2] %2d  %10.4f  %20.4f  %9.4f  %s' % (li, m23, need, gamma, flag), flush=True)

gs = sorted(r[3] for r in rows)
print('[p2] 所需 gamma: min=%.4f 中位=%.4f max=%.4f' % (gs[0], gs[len(gs)//2], gs[-1]), flush=True)
print('[p2] clip 上限 0.3 能覆盖的层数: %d/%d' % (sum(1 for g in gs if g <= 0.3), len(gs)), flush=True)
print('[p2] 需要 gamma>=0.5 的层数: %d/%d' % (sum(1 for g in gs if g >= 0.5), len(gs)), flush=True)
print('PROBE2_DONE', flush=True)
