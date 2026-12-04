#!/usr/bin/env python3
"""实验 04：QKV 一次真实计算的手把手跟踪（玩具规模，数字可逐项核对）。

目的
    1. 说清 token ID 和向量不是一回事：ID 只是索引，第一步是**查表**（embedding）。
    2. 说清 Q/K/V 是怎么从 x 乘出来的，以及注意力三步（打分 / softmax / 加权求和）。
    3. 证明"逐字循环算 q·k" 和 "整段一次矩阵乘" 是同一件事。

运行
    python3 experiments/02-mla/04_qkv_walkthrough.py
"""
import numpy as np

np.set_printoptions(precision=3, suppress=True, linewidth=120)


def rule(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def main():
    rng = np.random.default_rng(0)

    # ---------- 0. 一句话，四个 token ----------
    toks = ["我", "爱", "吃", "苹果"]
    ids = [3, 7, 1, 5]          # 真实 tokenizer 会给出 6 位数的 ID，这里用小整数方便看
    vocab = 8
    d_model = 6                 # 真实 V3 是 7168；玩具用 6 维，能手算
    d_head = 3                  # 真实 V3 每头 192（内容 128 + 位置 64）；玩具用 3 维

    rule("① 分词：文本 → token → ID")
    print(f"{'位置':<4}{'token':<8}{'ID':>4}")
    for i, (t, k) in enumerate(zip(toks, ids)):
        print(f"{i:<4}{t:<8}{k:>4}")
    print("\n注意：ID 是一个**序号**，不是向量，也不是数值大小有意义的数（ID 3 和 ID 7 没有算术关系）。")

    # ---------- 1. embedding：查表 ----------
    E = rng.normal(0, 1, size=(vocab, d_model)) * 0.5
    X = E[ids]                  # 关键：这是"按行取"，不是乘法
    rule("② embedding：用 ID 去表里取一行（查表，不是相乘）")
    print("embedding 表 E 的形状:", E.shape, " （词表大小 × 维度）")
    print("\nE 的前两行（示意）:")
    print(E[:2])
    print("\n取出来的 X（4 个 token × 6 维）—— 这才是网络真正的输入:")
    for i, t in enumerate(toks):
        print(f"  x[{i}] ({t}) = {X[i]}")

    # ---------- 2. 三个投影矩阵 ----------
    Wq = rng.normal(0, 0.6, size=(d_model, d_head))
    Wk = rng.normal(0, 0.6, size=(d_model, d_head))
    Wv = rng.normal(0, 0.6, size=(d_model, d_head))
    rule("③ 三个投影矩阵（每一层都有自己的一套，这里只演示一层）")
    print("W_Q 形状", Wq.shape, "（6 维 → 3 维，即每头 3 维）")
    print(Wq)

    # ---------- 3. 一次矩阵乘得到所有位置的 q/k/v ----------
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    rule("④ 整段算一次矩阵乘：Q = X·W_Q（不是逐字循环）")
    print("X(4×6) @ W_Q(6×3) = Q(4×3)")
    print(Q)
    print("\n逐项验证第 4 行（苹果）：X[3] · W_Q 的每一列 =", X[3] @ Wq)
    print("和上面 Q 的第 4 行一致 →", np.allclose(X[3] @ Wq, Q[3]))

    # ---------- 4. 打分：以最后一个位置 苹果 为例 ----------
    rule("⑤ 打分：q(苹果) 和每个位置的 k 做点积（只看因果的前 4 个位置）")
    q3 = Q[3]
    print("q(苹果) =", q3)
    raw = []
    for j, t in enumerate(toks):
        prod = q3 * K[j]
        s = prod.sum()
        raw.append(s)
        print(f"  q·k[{j}]({t}) = {' + '.join(f'{p:+.3f}' for p in prod)} = {s:+.3f}")
    raw = np.array(raw)

    # ---------- 5. 缩放 + softmax ----------
    rule("⑥ 除以 √d_head（这里是 √3 ≈ 1.732）再 softmax")
    scaled = raw / np.sqrt(d_head)
    print("原始分数      :", raw)
    print("除以 √3 之后  :", scaled)
    e = np.exp(scaled - scaled.max())
    w = e / e.sum()
    print("softmax 权重  :", w, "  (和为", w.sum(), ")")

    # ---------- 6. 加权求和得到输出 ----------
    rule("⑦ 输出 = 权重 × V 逐项相加")
    for j, t in enumerate(toks):
        print(f"  {w[j]:.3f} × v[{j}]({t}) = {w[j] * V[j]}")
    out = w @ V
    print("\n相加得到 out_苹果 =", out)
    print("逐项验证第 1 个分量:", " + ".join(f"{w[j]:.3f}×{V[j][0]:+.3f}" for j in range(4)),
          "=", sum(w[j] * V[j][0] for j in range(4)))

    # ---------- 7. 如果不用矩阵乘、逐 token 循环 ----------
    rule("⑧ 交叉验证：逐 token 循环 与 整段矩阵乘 结果相同")
    out_loop = np.zeros(3)
    for j in range(4):
        out_loop += w[j] * V[j]
    print("循环版:", out_loop)
    print("矩阵版:", out)
    print("一致 →", np.allclose(out_loop, out))

    # ---------- 8. decode 一步长什么样 ----------
    rule("⑨ decode 时的样子：只来 1 个新 token，K/V 从缓存里取")
    x_new = E[6]
    q_new, k_new, v_new = x_new @ Wq, x_new @ Wk, x_new @ Wv
    K_all = np.vstack([K, k_new])     # 复制出来的缓存（真实实现是分页缓存）
    V_all = np.vstack([V, v_new])
    s2 = (q_new @ K_all.T) / np.sqrt(d_head)
    w2 = np.exp(s2 - s2.max()); w2 = w2 / w2.sum()
    print("新 token 的 q:", q_new)
    print("新的权重（注意：前 4 个位置仍在参与）:", w2)
    print("输出:", w2 @ V_all)

    rule("结论")
    print("1) ID 只是索引 → 查 embedding 表得到向量 x（查表，不是相乘）")
    print("2) x 乘 W_Q / W_K / W_V 得到 q / k / v；每一层、每一头各有一套")
    print("3) 打分 = q·k，缩放 = ÷√d，归一化 = softmax，输出 = 权重×V 求和")
    print("4) 整段 prompt 是一次矩阵乘；decode 每次只有 1 行 Q，K/V 全部来自缓存")


if __name__ == "__main__":
    main()
