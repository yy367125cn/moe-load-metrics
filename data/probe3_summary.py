# -*- coding: utf-8 -*-
#
# ⚠️ 依赖说明：本脚本 import train / config / moe / session_ckpt ——
#    这四个文件**不在本发布包内**（本包是分析包）。要运行它，
#    需把仓库根（含上述四个文件）加入 sys.path，并设 PROBE_CKPT。
#    没有这些依赖时会以 ModuleNotFoundError 退出，属预期行为。
#
"""probe3_summary.py — 把「级需要多大 bias」与「全局 sign 是否配合」合并，预测可翻层数"""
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
DATA = os.path.join(_ROOT, "data")
if not CKPT:
    sys.exit("[probe] 缺少 PROBE_CKPT：请指向你的 130 步 base ckpt 目录（含 meta 的 ckpt 根）")
cfg = solve(1.2, 0.625, vocab=48000, top_k=2)
dev = torch.device('npu:0')
with torch.device(dev):
    model = T.MiniMoE(cfg)
model = model.to(torch.bfloat16)
set_router_mode(model, 'none')
cm = CheckpointManager(CKPT, keep=1)
cm.load_into(cm.latest_step(), model=model, optimizer=None, verbose=False)


stream = T.build_token_stream(DATA, cfg)
x, y = stream.get_batch(0, 2, dev)

rec = {}
layers = [m for m in model.modules() if isinstance(m, MoELayer)]
for li, m in enumerate(layers):
    orig = m.router.forward
    def make(li, orig):
        def f(inp):
            out = orig(inp)
            rec[li] = out[0].detach().float()
            return out
        return f
    m.router.forward = make(li, orig)

with torch.no_grad():
    _, auxes = model(x)

# 全局 frac（来自本 batch 各层 counts）
glob = torch.zeros(cfg.n_experts)
for li in range(len(layers)):
    idx = auxes[li]['topk_idx'].detach().reshape(-1)
    glob += torch.bincount(idx.cpu(), minlength=cfg.n_experts).float()
frac = glob / glob.sum()
tgt = 1.0 / cfg.n_experts
gsign = ['+' if v < tgt else '-' for v in frac.tolist()]   # + = 欠载，抬
print('[p3] 全局 frac %s' % [round(v, 4) for v in frac.tolist()], flush=True)
print('[p3] 全局 sign %s  (+ 抬 / - 压)' % gsign, flush=True)

GAMMA = 0.2   # SBER 实际单次步长
CLIP = 0.3    # clip 上限

print('[p3] 层  top2   top2的sign   需要的gamma  可翻?', flush=True)
can = 0
detail = []
for li in range(len(layers)):
    lg = rec[li].reshape(-1, cfg.n_experts)
    s, i = torch.sort(lg, dim=-1, descending=True)
    top2 = i[:, :2].reshape(-1)
    top2 = torch.bincount(top2.cpu(), minlength=cfg.n_experts).argsort(descending=True)[:2].tolist()
    need = min((s[:, 1] - s[:, k]).median().item() for k in range(2, cfg.n_experts))
    g = need / 2.0
    signs = [gsign[t] for t in top2]
    # 可翻的条件：至少一个 top2 被压(-)，且 g <= CLIP（两向合计 2*g <= 2*CLIP）
    ok = ('-' in signs) and (g <= CLIP)
    if ok:
        can += 1
    detail.append((li, top2, signs, g, ok))
    print('[p3] %2d  %s  %s   %8.4f  %s' % (li, top2, ''.join(signs), g, 'YES' if ok else 'no'), flush=True)

print('[p3] 预测可翻层数 = %d/28' % can, flush=True)
print('[p3] 对应活性 = 2 + %d/28 = %.2f' % (can, 2 + can / 28.0), flush=True)
print('PROBE3_DONE', flush=True)
