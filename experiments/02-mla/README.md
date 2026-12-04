# 实验 02 · MLA（Multi-head Latent Attention）

配套笔记：`notes/02-V3-MLA.md`

## 目的

用**官方代码本身**（不是重写的玩具实现）验证三件事：

1. **吸收是恒等变换**：只缓存 576 维 latent 与物化每头 K/V，输出必须逐位接近。
2. **省多少**：V3 真实配置下 KV cache 的确切数字（576 vs 32768 等）。
3. **结构理解对不对**：从 config 解析式推参数量，能否复现官方 671B / 36.6B / MTP 11.5B。

## 环境

- Python 3.11 + torch（2.11.0，CPU/MPS 均可，无需 CUDA）
- 不需要下载任何模型权重；`vendor/` 里只有源码与 config（合计 < 150 KB）

## 命令

```bash
cd ~/sd/deepseek-study
python3 experiments/02-mla/01_mla_absorb_equiv.py
python3 experiments/02-mla/02_cache_math.py
python3 experiments/02-mla/03_param_table.py
```

## 结果（2026-12-02，M1 / 16GB / Python 3.11 / torch 2.11.0）

### 01 吸收 ≡ 朴素

```
[naive]  k_cache (2,32,4,24) 24.0 KiB + v_cache (2,32,4,16) 16.0 KiB  → 1.25 KiB/token
[absorb] kv_cache (2,32,16)  4.0 KiB + pe_cache (2,32,8)  2.0 KiB      → 0.19 KiB/token
prefill  : max|naive-absorb| = 3.725e-09
decode@6: max|naive-absorb| = 1.863e-09
decode@7: max|naive-absorb| = 2.328e-09
```

### 02 内存账（V3 真实配置，bf16）

| 方案 | 元素/token/层 | KiB/token（61 层） | 128K 单序列 |
|---|---|---|---|
| V3 吸收式 MLA | 576 | 68.6 | 8.58 GiB |
| V3 物化式 MLA | 40960 | 4880.0 | 610.00 GiB |
| 同规模 MHA(128 头) | 32768 | 3904.0 | 488.00 GiB |
| 同规模 GQA(8 组) | 2048 | 244.0 | 30.50 GiB |

### 03 参数量复核

| 指标 | 解析式计算 | 官方文档 | 偏差 |
|---|---|---|---|
| 主模型总量 | 671.03B | 671.00B | +0.00% |
| 每 token 激活 | 36.63B | 36.60B | +0.07% |
| MTP 模块 | 11.61B | 11.50B | +0.96% |
| 16B 版总量 | 15.71B | 15.70B | +0.04% |

## 结论

1. MLA 的省显存**全部来自"只缓存 latent + 把上投影吸收进 Q/输出"**；物化式 MLA 的 cache 比 MHA 还大，
   所以"用了 MLA 就省"是错的，得看实现。
2. 吸收是**结合律**而非近似（1e-9 量级误差），代价是 prefill/decode 需要两套 kernel 路径。
3. 61 层里 MoE 占 97% 参数、注意力只占 1.7%；MLA 省的是**显存与带宽**，不是让模型变小。

## 踩坑（复现时会遇到）

1. `model.py` 依赖 `kernel`（FP8/Triton）。bf16/fp32 路径不调用它，用桩模块即可。
2. 官方代码不做权重初始化（`torch.empty`），必须手动填数，否则 nan。
3. `attn_impl` 是模块级全局量，forward 也读它 → 同一进程内两个实例不能各用各的实现。
4. MLA 的 score 布局是 `(b, seqlen, heads, kv)`，2D 因果 mask `(L,L)` 才是对的（内部 `unsqueeze(1)` 后广播成 `(1,L,1,L)`）。

## 文件

- `01_mla_absorb_equiv.py` — 等价性验证（import 官方 `vendor/model.py`）
- `02_cache_math.py` — 纯算术，不依赖 torch
- `03_param_table.py` — 纯算术，读 `vendor/config_*.json`
- `04_qkv_walkthrough.py` — QKV 手把手：ID → 查表 → Q/K/V → 打分 → softmax → 加权求和（含逐项手算校验）
- `05_attn_to_next_token.py` — 4 个位置各自的输出、4×4 权重矩阵、残差/归一化/lm_head → logits → 采样出下一个词
- `vendor/` — 官方源码快照，来源与 sha256 见 `vendor/SOURCE.md`（MIT 代码 / 自定义 Model License）
