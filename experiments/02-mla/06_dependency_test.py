#!/usr/bin/env python3
"""实验 06：改任意一个 token，下一个词的概率分布都会变（证明"四个都参与"）。

目的
    用玩具模型验证：最后一个位置的输出并不是只看最后一个词，而是把前面所有位置
    的 V 按权重混进来；所以改动任何一个位置，最终概率分布都会变化。

运行
    python3 experiments/02-mla/06_dependency_test.py
"""
import numpy as np

np.set_printoptions(precision=3, suppress=True, linewidth=140)

VOCAB = ["我", "爱", "吃", "苹果", "。", "？", "猫", "狗"]
BASE = [0, 1, 2, 3]   # 我/爱/吃/苹果（和 04/05 用了不同 id，所以绝对值不同，这里只看"变没变"）


def build(ids):
    rng = np.random.default_rng(0)
    d_model, d_head = 6, 3
    E = rng.normal(0, 1, (8, d_model)) * 0.5
    Wq = rng.normal(0, 0.6, (d_model, d_head))
    Wk = rng.normal(0, 0.6, (d_model, d_head))
    Wv = rng.normal(0, 0.6, (d_model, d_head))
    Wo = rng.normal(0, 0.6, (d_head, d_model))
    Whead = rng.normal(0, 0.8, (d_model, 8))
    g = np.ones(d_model)

    X = E[ids]
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    n = len(ids)
    S = Q @ K.T / np.sqrt(d_head)
    S = S + np.triu(np.full((n, n), -np.inf), 1)
    Wt = np.exp(S - S.max(axis=1, keepdims=True))
    Wt = Wt / Wt.sum(axis=1, keepdims=True)
    OUT = Wt @ V
    h = X + OUT @ Wo
    h = h / np.sqrt((h ** 2).mean(axis=1, keepdims=True) + 1e-6) * g
    logits = h[-1] @ Whead
    p = np.exp(logits - logits.max()); p = p / p.sum()
    return Wt[-1], p


def show(tag, ids):
    w, p = build(ids)
    words = [VOCAB[i] for i in ids]
    top = np.argsort(-p)[:3]
    print(f"{tag:16s} 句子={'/'.join(words):14s} 最后位置权重={w}  top3=" +
          ", ".join(f"{VOCAB[j]} {p[j]:.3f}" for j in top))
    return p


def main():
    print("=" * 92)
    print("改动任意一个位置，最后一个位置的注意力权重与下一个词分布都会变")
    print("=" * 92)
    base = show("基线", BASE)
    for tag, ids in [("改第 1 个词", [4, 1, 2, 3]),
                     ("改第 2 个词", [0, 5, 2, 3]),
                     ("改第 4 个词", [0, 1, 2, 6])]:
        p = show(tag, ids)
        print(f"{'':16s} 与基线分布的 L1 距离 = {np.abs(p - base).sum():.3f}"
              f"（0 = 完全没影响）")

    print("\n结论：任何一个位置改动，都会改变最后位置的权重，从而改变输出概率。")
    print("所以'下一个词与前面所有 token 相关'是对的；但注意：")
    print("  参与'汇总'的是每个位置的 V（以及被匹配的 K），")
    print("  而位置 1/2/3 各自的输出行本身不进 logits —— 只有最后一个位置那一行进。")


if __name__ == "__main__":
    main()
