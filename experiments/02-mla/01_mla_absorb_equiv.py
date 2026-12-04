#!/usr/bin/env python3
"""实验 01：MLA 的"吸收"等价性 —— 同一份权重、两种注意力实现，输出必须一致。

目的
    证明 DeepSeek-V3 的 inference/model.py 里 attn_impl="absorb" 不是近似，而是与
    "先还原 k_nope / v 再做普通注意力"（naive）在数学上完全等价。
    等价是 MLA 能把 KV cache 压到 576 个数/层的唯一理由：只有等价，才能只缓存 latent。

做法
    直接 import 官方 vendor/model.py（不重写实现），用极小配置建两个 MLA 实例：
    一个 naive（物化 k/v 缓存），一个 absorb（只缓存 latent c_KV + k_pe），
    把 naive 的权重灌给 absorb，喂同样的输入，比较输出。

运行
    python3 experiments/02-mla/01_mla_absorb_equiv.py
"""
from pathlib import Path
import importlib.util
import sys
import types

import torch

VENDOR = Path(__file__).resolve().parent / "vendor"
MODEL_PY = VENDOR / "model.py"


def load_official_model_module():
    """加载官方 model.py。

    model.py 顶部有 `from kernel import act_quant, weight_dequant, fp8_gemm`（FP8 专用，
    Triton 实现）。本实验只用 bf16/fp32 路径：Linear.dtype 不是 fp8 时 linear() 不会碰这三个
    函数，所以用一个抛错的桩模块占位即可，不需要 CUDA，也不需要编译 kernel。
    """
    stub = types.ModuleType("kernel")

    def _unused(*args, **kwargs):
        raise RuntimeError("FP8 kernel 桩：本实验只走 bf16/fp32 路径")

    stub.act_quant = stub.weight_dequant = stub.fp8_gemm = _unused
    sys.modules["kernel"] = stub

    spec = importlib.util.spec_from_file_location("dsv3_model", MODEL_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cache_report(m, tag):
    """打印该实例真实分配的缓存张量：这是"省显存"最直接的证据。"""
    rows = []
    for name in ("k_cache", "v_cache", "kv_cache", "pe_cache"):
        if hasattr(m, name):
            t = getattr(m, name)
            rows.append((name, tuple(t.shape), t.numel() * t.element_size()))
    total = sum(r[2] for r in rows)
    per_token = total / (m.k_cache.shape[1] if hasattr(m, "k_cache") else m.kv_cache.shape[1])
    print(f"[{tag}] 缓存张量：")
    for name, shape, nbytes in rows:
        print(f"    {name:9s} shape={str(shape):24s} {nbytes/1024:8.1f} KiB")
    print(f"    合计 {total/1024:8.1f} KiB / batch, 每 token {per_token/1024:7.2f} KiB")
    return {name: shape for name, shape, _ in rows}


def main():
    dsv3 = load_official_model_module()
    dsv3.Linear.dtype = torch.float32  # 默认 bf16；CPU 上 fp32 比较更干净

    args = dsv3.ModelArgs(
        max_batch_size=2,
        max_seq_len=32,
        dim=64,
        n_heads=4,
        q_lora_rank=8,
        kv_lora_rank=16,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        n_routed_experts=4,
        n_activated_experts=2,
        vocab_size=128,
        n_layers=1,
    )
    torch.manual_seed(0)

    dsv3.attn_impl = "naive"
    m_naive = dsv3.MLA(args)
    # 官方 inference/model.py 不做权重初始化（全部 torch.empty，等 checkpoint 覆盖），
    # 直接跑会读到未初始化内存里的 nan/inf。这里手工填一组有限的随机数。
    with torch.no_grad():
        for _, p in m_naive.named_parameters():
            p.fill_(1.0) if p.dim() <= 1 else p.normal_(0, 0.02)

    dsv3.attn_impl = "absorb"
    m_absorb = dsv3.MLA(args)
    m_absorb.load_state_dict(m_naive.state_dict())  # 同一份权重

    print("=== 1. 缓存分配对比（同样 2 条序列、32 个位置）===")
    s_naive = cache_report(m_naive, "naive")
    s_absorb = cache_report(m_absorb, "absorb")

    # naive: 每 token 每 head 存 k(nope+rope) + v；absorb: 每 token 只存 latent + k_pe
    k, v = s_naive["k_cache"], s_naive["v_cache"]
    per_tok_naive = k[-2] * (k[-1] + v[-1])
    per_tok_absorb = s_absorb["kv_cache"][-1] + s_absorb["pe_cache"][-1]
    print(f"\n每 token 每层元素数：naive={per_tok_naive}  absorb={per_tok_absorb}  "
          f"压缩 {per_tok_naive/per_tok_absorb:.2f}x")
    print("（换成 V3 真实配置：naive=4 9600，absorb=576，压缩 71.1x，见 02_cache_math.py）")

    print("\n=== 2. 前向输出对比（prefill 6 个 token + decode 2 步）===")
    freqs = dsv3.precompute_freqs_cis(args)
    b, L = 2, 6
    x_prefill = torch.randn(b, L, args.dim, generator=torch.Generator().manual_seed(1))
    # 注意 scores 的布局是 (b, seqlen, heads, kv)（见 einsum "bshd,bthd->bsht"），
    # 所以官方那套 2D 因果 mask (L, L) 经 mask.unsqueeze(1) 后正好广播成 (1, L, 1, L)。
    mask = torch.full((L, L), float("-inf")).triu_(1)

    # 注意：attn_impl 是 model.py 的模块级全局量，forward 里读的也是它，
    # 所以每次调用前必须切回来（官方 generate.py 也是启动时定一次、全进程共用）。
    def run(impl, module, *a):
        dsv3.attn_impl = impl
        return module(*a)

    torch.manual_seed(7)
    y0_naive = run("naive", m_naive, x_prefill, 0, freqs[0:L], mask)
    torch.manual_seed(7)
    y0_absorb = run("absorb", m_absorb, x_prefill, 0, freqs[0:L], mask)
    d0 = (y0_naive - y0_absorb).abs().max().item()
    print(f"prefill  : max|naive-absorb| = {d0:.3e}   naive[:2]={y0_naive.flatten()[:2].tolist()}")

    assert d0 < 1e-5, "absorb 与 naive 不等价，说明我对 W_UK/W_UV 吸收方向的理解有误"

    # 逐 token decode：只喂 1 个 token，start_pos 累加，两个实现各自追加自己的缓存
    maxdiff = d0
    for step in range(2):
        pos = L + step
        xt = torch.randn(b, 1, args.dim, generator=torch.Generator().manual_seed(100 + step))
        ya = run("naive", m_naive, xt, pos, freqs[pos:pos + 1], None)
        yb = run("absorb", m_absorb, xt, pos, freqs[pos:pos + 1], None)
        d = (ya - yb).abs().max().item()
        maxdiff = max(maxdiff, d)
        print(f"decode@{pos}: max|naive-absorb| = {d:.3e}")

    print("\n=== 3. 结论 ===")
    print(f"两种实现在 prefill 与 decode 上最大绝对误差 {maxdiff:.2e}（float32 舍入级别），")
    print("即：只缓存 latent 也足以复现完整 K/V 注意力的结果 —— '吸收'是恒等变换，不是近似。")
    assert maxdiff < 1e-5


if __name__ == "__main__":
    main()
