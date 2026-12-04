#!/usr/bin/env python3
"""实验 02：MLA 的 KV cache 到底省多少 —— 用 V3 / V3-16B 的真实配置算账。

目的
    把"MLA 省显存"从口号变成可复核的数字：每 token 每层缓存多少个 float，
    以及 8K / 32K / 128K 上下文下单条序列要多少显存。

运行
    python3 experiments/02-mla/02_cache_math.py
"""
import json
from pathlib import Path

VENDOR = Path(__file__).resolve().parent / "vendor"
BYTES = {"bf16": 2, "fp8": 1}


def mla_elements(heads, nope, rope, v_dim, kv_lora, mode):
    """每 token 每层缓存元素数。

    mode="latent"  —— 吸收式（官方 attn_impl="absorb"）：只存 c_KV(kv_lora) + k_pe(rope)
    mode="naive"   —— 物化式（官方 attn_impl="naive" / HF modeling_deepseek.py）：
                      每 head 存 k(nope+rope) + v(v_dim)
    """
    if mode == "latent":
        return kv_lora + rope
    return heads * (nope + rope + v_dim)


def gqa_elements(kv_heads, head_dim):
    return kv_heads * 2 * head_dim


def main():
    with open(VENDOR / "config_671B.json") as f:
        c671 = json.load(f)
    with open(VENDOR / "config_16B.json") as f:
        c16 = json.load(f)

    schemes = [
        ("V3 吸收式 MLA", mla_elements(c671["n_heads"], c671["qk_nope_head_dim"],
                                      c671["qk_rope_head_dim"], c671["v_head_dim"],
                                      c671["kv_lora_rank"], "latent"),
         c671["n_layers"]),
        ("V3 物化式 MLA(naive)", mla_elements(c671["n_heads"], c671["qk_nope_head_dim"],
                                             c671["qk_rope_head_dim"], c671["v_head_dim"],
                                             c671["kv_lora_rank"], "naive"),
         c671["n_layers"]),
        ("同规模 MHA(128 头)", 128 * 2 * 128, c671["n_layers"]),
        ("同规模 GQA(8 组)", gqa_elements(8, 128), c671["n_layers"]),
        ("Llama-3.1-70B GQA(8/64 头)", gqa_elements(8, 128), 80),
        ("V3-16B 吸收式 MLA", mla_elements(c16["n_heads"], c16["qk_nope_head_dim"],
                                         c16["qk_rope_head_dim"], c16["v_head_dim"],
                                         c16["kv_lora_rank"], "latent"),
         c16["n_layers"]),
    ]

    print("每 token 每层缓存元素数（bf16 下 1 个元素 = 2 B）")
    print(f"{'方案':26s}{'元素/token/层':>14s}{'字节/token/层':>15s}{'KiB/token(全层)':>18s}")
    for name, per_layer, layers in schemes:
        b = per_layer * BYTES["bf16"]
        print(f"{name:26s}{per_layer:>14d}{b:>15d}{per_layer * layers * BYTES['bf16'] / 1024:>18.1f}")

    base = 128 * 2 * 128 * c671["n_layers"] * 2  # 同规模 MHA 的字节/token
    for name, per_layer, layers in schemes[:4]:
        tot = per_layer * layers * 2
        print(f"  相对同规模 MHA：{name:22s} {base / tot:6.1f}x 更小"
              if tot < base else f"  相对同规模 MHA：{name:22s} {tot / base:6.2f}x 更大")

    print("\n单条序列的 KV cache 总量（bf16，全 61 层；128K 上下文时）")
    ctx = 128 * 1024
    for name, per_layer, layers in schemes[:4]:
        gib = per_layer * layers * ctx * 2 / 2**30
        print(f"  {name:26s} {gib:8.2f} GiB")

    print("\n几个能记住的比例：")
    print("  · V3 吸收式 576 个 = 512(latent c_KV) + 64(带 RoPE 的 k_pe)，与头数无关")
    print("  · 576 / 32768(同规模 MHA) = 1/56.9；576 / 2048(GQA-8) = 1/3.56")
    print("  · 物化式 MLA 反而比 MHA 更大：每 head 是 192+128=320 维，不是 256 维")


if __name__ == "__main__":
    main()
