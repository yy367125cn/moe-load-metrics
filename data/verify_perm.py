import os, sys
#
# ⚠️ 依赖说明：本脚本 import train / config / moe / session_ckpt ——
#    这四个文件**不在本发布包内**（本包是分析包）。要运行它，
#    需把仓库根（含上述四个文件）加入 sys.path，并设 PROBE_CKPT。
#    没有这些依赖时会以 ModuleNotFoundError 退出，属预期行为。
#
import torch
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE) if os.path.basename(_HERE) == "data" else _HERE
sys.path.insert(0, _ROOT)
import train as T
from config import solve
from moe import MoELayer, set_router_mode
from session_ckpt import CheckpointManager
cfg = solve(1.2, 0.625, vocab=48000, top_k=2)
dev = torch.device('npu:0')
with torch.device(dev):
    model = T.MiniMoE(cfg)
model = model.to(torch.bfloat16)
set_router_mode(model, 'sber')
CKPT = os.environ.get("PROBE_CKPT")
if not CKPT:
    sys.exit("[probe] 缺少 PROBE_CKPT：请指向你的 130 步 base ckpt 目录（含 meta 的 ckpt 根）")
DATA = os.path.join(_ROOT, "data")
cm = CheckpointManager(CKPT, keep=1)
cm.load_into(cm.latest_step(), model=model, optimizer=None, verbose=False)

stream = T.build_token_stream(DATA, cfg)
x, y = stream.get_batch(0, 2, dev)
layers = [m for m in model.modules() if isinstance(m, MoELayer)]

def act(tag):
    with torch.no_grad():
        _, auxes = model(x)
    tot = 0
    for li in range(len(layers)):
        idx = auxes[li]['topk_idx'].detach().cpu().reshape(-1, 2)
        tot += len(set(map(tuple, torch.sort(idx, dim=1)[0].tolist())))
    print('[v] %-28s 28层组合总数=%d' % (tag, tot), flush=True)

for m in layers: m.router.bias.zero_()
act('全零 bias')

# 关键：给每个专家不同的随机常数（打乱偏好）—— 顺序仍对每 token 相同
g = torch.Generator().manual_seed(7)
for m in layers:
    b = torch.randn(cfg.n_experts, generator=g) * 2.0
    m.router.bias.copy_(b.to(m.router.bias.dtype).to(m.router.bias.device))
act('随机常数 bias(±2)')

# 极端：完全按"专家序号越大越优先"
for m in layers:
    b = torch.arange(cfg.n_experts, dtype=torch.float32) * 2.0
    m.router.bias.copy_(b.to(m.router.bias.dtype).to(m.router.bias.device))
act('单调递增 bias(0..14)')
print('VERIFY_DONE', flush=True)
