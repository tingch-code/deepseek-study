#!/usr/bin/env python3
"""实验 05：从注意力输出到"下一个词" —— 把 QKV 之后的链路接上。

目的
    1. 每个位置都有自己的 q/k/v，输出也是每个位置一行（4×3 矩阵），不是只有最后一个。
    2. 因果掩码：位置 i 只能看 j<=i，所以权重矩阵是下三角。
    3. 注意力输出 → 残差 → 归一化 → lm_head → logits → 采样，才得到"下一个词"。

运行
    python3 experiments/02-mla/05_attn_to_next_token.py
"""
import numpy as np

np.set_printoptions(precision=3, suppress=True, linewidth=140)


def rule(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def rmsnorm(x, g, eps=1e-6):
    return x / np.sqrt((x ** 2).mean() + eps) * g


def main():
    rng = np.random.default_rng(0)
    toks = ["我", "爱", "吃", "苹果"]
    vocab_words = ["我", "爱", "吃", "苹果", "。", "？", "猫", "狗"]
    ids = [3, 7, 1, 5]
    d_model, d_head = 6, 3
    n = len(toks)

    E = rng.normal(0, 1, (8, d_model)) * 0.5
    X = E[ids]
    Wq = rng.normal(0, 0.6, (d_model, d_head))
    Wk = rng.normal(0, 0.6, (d_model, d_head))
    Wv = rng.normal(0, 0.6, (d_model, d_head))
    Wo = rng.normal(0, 0.6, (d_head, d_model))     # 输出投影：3 → 6
    g1 = np.ones(d_model)
    g2 = np.ones(d_model)
    Whead = rng.normal(0, 0.8, (d_model, 8))       # 真实的 lm_head 是 7168 × 129280

    Q, K, V = X @ Wq, X @ Wk, X @ Wv

    rule("① 4 个位置各自的 Q（每一行是一个 token 的 query）")
    for i, t in enumerate(toks):
        print(f"  q[{i}]({t}) = {Q[i]}")

    rule("② 因果掩码后的注意力权重矩阵（4×4）：第 i 行 = 位置 i 看所有位置的比例")
    S = Q @ K.T / np.sqrt(d_head)
    mask = np.triu(np.full((n, n), -np.inf), k=1)   # 未来位置置 -inf
    S_masked = S + mask
    W = np.exp(S_masked - S_masked.max(axis=1, keepdims=True))
    W = W / W.sum(axis=1, keepdims=True)
    print("原始分数 Q·Kᵀ / √d:")
    print(S)
    print("\n遮掉未来后的权重（上三角为 0）:")
    print(W)
    print("\n每行之和:", W.sum(axis=1), " ← 每行都归一化过")

    rule("③ 输出矩阵：4 个位置各自一行（不是只有最后一个）")
    OUT = W @ V
    for i, t in enumerate(toks):
        print(f"  out[{i}]({t}) = {OUT[i]}")

    rule("④ 残差 + 归一化 + lm_head → logits（真实的 7168 × 129280）")
    out6 = OUT @ Wo                    # 先过输出投影，回到 6 维
    h = X + out6                       # 残差：原始 x + 注意力输出
    h_norm = rmsnorm(h, g1)
    logits = h_norm @ Whead            # 6 → 8（玩具词表）
    last = logits[-1]                  # 只取最后一个位置！
    prob = np.exp(last - last.max()); prob = prob / prob.sum()

    print("最后一个位置（苹果）的 h（残差之后）:")
    print("  ", h[-1])
    print("归一化之后:")
    print("  ", h_norm[-1])
    print("\nlogits（词表 8 个词）:")
    for w, l in zip(vocab_words, last):
        print(f"  {w}  {l:+.3f}")
    print("\nsoftmax 概率:")
    order = np.argsort(-prob)
    for j in order:
        print(f"  {vocab_words[j]}  {prob[j]:.3f}")
    print(f"\n→ 采样得到下一个词：{vocab_words[order[0]]}（这里只是玩具随机权重，没有语义）")

    rule("⑤ 为什么只取最后一个位置")
    print("生成第 N+1 个词，需要的是'位置 N 看完整个上下文之后的向量'。")
    print("其它位置（我/爱/吃）的 h 只用于给后面用的 K/V，不再需要它们的后续输出。")
    print("而 K/V 已经缓存，所以 decode 时每个位置只需算 1 行 Q。")

    rule("⑥ hidden state 是什么、为什么缓存里没有它")
    print("hidden state = 每个位置在每一层'流入'的那条向量（残差流上的 h）。")
    print("KV cache 只存 K/V 投影的产物，不存 h —— 因为 h 只在'下一步要用的那一行'才被需要。")
    print("所以命中前缀缓存后，最后位置仍要从 embedding 起重新跑完所有层，才能得到 h_last。")


if __name__ == "__main__":
    main()
