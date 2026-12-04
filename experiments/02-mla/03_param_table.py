#!/usr/bin/env python3
"""实验 03：从 config 推出参数量表 —— 核对 671B / 36.6B / MTP 11.5B 这几个官方数字。

目的
    不下载 671B 权重（685 GB，本机不可能），只用 config + 结构定义做解析式计数，
    再和官方文档给的数字对齐。对不上就说明我对 MLA / MoE 结构的一处理解错了。

核对基准（vendor/README_WEIGHTS.md，官方文件）
    · 主模型 671B，激活 36.6B（含 0.9B 输出 head）
    · MTP 模块 11.5B 独有参数，激活 1.5B（含 0.9B 输出 head，embed/head 与主模型共享）

运行
    python3 experiments/02-mla/03_param_table.py
"""
import json
from pathlib import Path

VENDOR = Path(__file__).resolve().parent / "vendor"


def attn_params(c):
    dim, h = c["dim"], c["n_heads"]
    nope, rope, v = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
    p = {}
    if c.get("q_lora_rank", 0):
        p["q_a(dim->qr)"] = dim * c["q_lora_rank"]
        p["q_norm"] = c["q_lora_rank"]
        p["q_b(qr->h*192)"] = c["q_lora_rank"] * h * (nope + rope)
    else:
        p["q(dim->h*192)"] = dim * h * (nope + rope)
    p["kv_a(dim->512+64)"] = dim * (c["kv_lora_rank"] + rope)
    p["kv_norm"] = c["kv_lora_rank"]
    p["kv_b(512->h*(128+128))"] = c["kv_lora_rank"] * h * (nope + v)
    p["o(h*128->dim)"] = h * v * dim
    return p


def dense_ffn_params(c):
    return {"gate_up_down(3*dim*inter)": 3 * c["dim"] * c["inter_dim"]}


def moe_params(c):
    dim, m = c["dim"], c["moe_inter_dim"]
    n_routed = c["n_routed_experts"]
    return {
        "gate(n_routed*dim)": n_routed * dim,
        "gate_bias(noaux_tc)": n_routed if dim == 7168 else 0,  # 官方 model.py: dim==7168 才建 bias
        "routed_experts": n_routed * 3 * dim * m,
        "shared_experts": 3 * dim * c["n_shared_experts"] * m,
    }


def moe_activated(c):
    dim, m = c["dim"], c["moe_inter_dim"]
    return (c["n_routed_experts"] * 0  # gate 也参与计算，下面单独加
            + c["n_activated_experts"] * 3 * dim * m
            + 3 * dim * c["n_shared_experts"] * m)


def summarize(c, tag):
    dim, n_layers, n_dense = c["dim"], c["n_layers"], c["n_dense_layers"]
    a = attn_params(c)
    attn = sum(a.values())
    dense = sum(dense_ffn_params(c).values())
    moe = sum(moe_params(c).values())
    norms = 2 * dim

    n_moe_layers = n_layers - n_dense

    print(f"=== {tag}：dim={dim} layers={n_layers}(前{n_dense}稠密) heads={c['n_heads']} "
          f"专家={c['n_routed_experts']}选{c['n_activated_experts']}+共享{c['n_shared_experts']} ===")
    print("  单层注意力：")
    for k, v in a.items():
        print(f"    {k:24s} {v/1e6:9.2f} M")
    print(f"    {'注意力小计':24s} {attn/1e6:9.2f} M")
    print(f"  稠密 FFN 层      {dense/1e6:9.2f} M / 层")
    print("  单层 MoE：")
    for k, v in moe_params(c).items():
        print(f"    {k:24s} {v/1e6:9.2f} M")
    print(f"    {'MoE 小计':24s} {moe/1e6:9.2f} M / 层")

    embed = c["vocab_size"] * dim
    main_total = embed + n_dense * (attn + dense + norms) + n_moe_layers * (attn + moe + norms) + dim + embed
    # 激活：每 token 只走 top-k 专家 + 共享专家
    act_per_moe = attn + c["n_routed_experts"] * dim + moe_activated(c) + norms
    act_per_dense = attn + dense + norms
    main_act = n_dense * act_per_dense + n_moe_layers * act_per_moe + dim + embed

    print(f"  主模型总计（含 embed/head 各 {embed/1e9:.2f}B）：{main_total/1e9:8.2f} B")
    print(f"  每 token 激活（含 embed/head）：{main_act/1e9:8.2f} B")

    # MTP 模块：1 层 Transformer（结构与主模型 MoE 层相同）+ eh_proj + 2 个 norm
    mtp = (attn + moe + norms) + 2 * dim * dim + 2 * dim
    print(f"  MTP 模块（1 层 + eh_proj，不含共享 embed/head）：{mtp/1e9:6.2f} B")
    print()
    return main_total, main_act, mtp


def main():
    with open(VENDOR / "config_671B.json") as f:
        c671 = json.load(f)
    with open(VENDOR / "config_16B.json") as f:
        c16 = json.load(f)

    total, act, mtp = summarize(c671, "DeepSeek-V3 (671B)")
    print("对照官方数字：")
    print(f"  主模型总量  解析 {total/1e9:7.2f}B  vs 官方 671.00B  偏差 {(total/671e9-1)*100:+.2f}%")
    print(f"  每 token 激活 解析 {act/1e9:7.2f}B  vs 官方  36.60B  偏差 {(act/36.6e9-1)*100:+.2f}%")
    print(f"  MTP 模块    解析 {mtp/1e9:7.2f}B  vs 官方  11.50B(独有)  偏差 {(mtp/11.5e9-1)*100:+.2f}%")
    print()

    t16, a16, m16 = summarize(c16, "DeepSeek-V3-16B（V2-Lite 架构）")
    print("对照公开数字（V2-Lite 15.7B / 激活 2.4B）：")
    print(f"  总量 解析 {t16/1e9:.2f}B  vs 15.70B 偏差 {(t16/15.7e9-1)*100:+.2f}%")
    print(f"  激活 解析 {a16/1e9:.2f}B  vs  2.40B 偏差 {(a16/2.4e9-1)*100:+.2f}%")


if __name__ == "__main__":
    main()
