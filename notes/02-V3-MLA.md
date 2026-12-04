# 阶段 2 · 主题 1：MLA（Multi-head Latent Attention）

- 建立：2026-12-02
- 源码快照：DeepSeek-V3（HF 仓库 `deepseek-ai/DeepSeek-V3`，sha `e815299b`，HF 侧最后更新 2025-03-27）
  → 本地副本 `experiments/02-mla/vendor/`，来源与许可见该目录 `SOURCE.md`
- 一句话结论：**MLA 不是"更省的注意力"，而是"把 KV 表示成低秩 latent，再把上投影吸收进 Q 和输出"的恒等变换**；
  省显存靠的是只缓存 latent，不牺牲每头表达力。

---

## 1. 问题：KV cache 为什么会爆

自回归解码时，每个 token 的每一层都要留存 K 和 V，供后续 token 关注。以标准 MHA 计：

    每 token 每层缓存 = 头数 × (k 维 + v 维)

DeepSeek-V3 的规模（`vendor/config_671B.json`）：128 头、qk_nope 128、qk_rope 64、v 128、61 层。
若是同规模 MHA：`128 × (128+128) = 32768` 个元素/token/层 —— 128K 上下文、单条序列就是 **488 GiB**（bf16）。
GQA 用"多头共享一组 KV"来省，但共享会直接削弱每头的表达力。

MLA 换了个方向：**不共享头，而是压缩"每个 token 的 KV 内容"这个向量本身**。

---

## 2. 机制：低秩联合压缩 + 解耦 RoPE + 吸收

### 2.1 缓存的是 latent，不是 K/V

对每个 token 的隐状态 `h`（dim=7168）：

    c_t   = W_DKV · h                      # 512 维，所谓 KV latent（kv_lora_rank）
    k_pe  = W_KR  · h                      # 64 维，专供 RoPE 的"位置键"（与头无关，全头共享）

（实现上这两段来自**同一个** `wkv_a`：输出维度是 `kv_lora_rank + qk_rope_head_dim`，
split 之后前 512 进 latent、后 64 进位置支 —— 见 `model.py:214` 与 `model.py:240-242`。）

只把 `c_t`（512）和 `k_pe`（64）写进 cache，共 **576 个数/token/层**，与头数无关。

需要"真正的"每头 K/V 时，再用上投影从 latent 还原：

    [k_nope ; v] = W_UKV · RMSNorm(c_t)    # 每头 128 + 128 维

### 2.2 为什么要单独留 64 维给 RoPE

RoPE 是**位置相关**的旋转：同一个 token 在不同位置，键向量不同。
若把 RoPE 直接作用在 `c_t` 上，那 cache 里的 latent 就带上了位置信息，**再也不能被一个静态矩阵吸收**
（吸收要求"键 = 常数矩阵 × 缓存向量"）。所以 DeepSeek 把键拆成两支：

- 内容支（`k_nope`，128/头）：无 RoPE，可吸收 → 只缓存 `c_t`
- 位置支（`k_pe`，64，全头共享）：带 RoPE，单独缓存 64 维

这就是论文里说的 **decoupled RoPE**：位置信息用一个很小的独立通道携带，内容部分才能保持可压缩、可吸收。

### 2.3 "吸收"（absorb）：两处矩阵乘法的结合律

朴素做法每步都要把 latent 上投影成每头 k/v（`W_UKV` 是 128×(128+128) 每头），那缓存就白省了。
MLA 把这两个上投影**吸收**掉：

**分数**（q·k，k = W_UK·c）

    q_nope · (W_UK[h] · c)  =  (q_nope · W_UK[h]) · c

→ 每个 query 先乘一次 `W_UK[h]`（维度 128→512），之后直接和 512 维 latent 做点积；
位置支再单独算 `q_pe · k_pe` 相加。

**输出**（Σ softmax·v，v = W_UV·c）

    Σ_t s_t · (W_UV[h] · c_t)  =  W_UV[h] · (Σ_t s_t · c_t)

→ 先在 512 维 latent 上做加权求和，最后乘一次 `W_UV[h]`（512→128）得到该头输出。

两处都只是**结合律**，没有近似 —— 实验 01 用官方代码验证到 1e-9 量级一致。

### 2.4 代价

| 省下来的 | 付出的 |
|---|---|
| KV cache 576 vs 32768（56.9x，vs 物化式 71.1x） | 每个 token 多一次 `q_nope·W_UK`（128×512）投影 |
| HBM 带宽（decode 阶段的主要瓶颈） | 注意力输出多一次 `W_UV` 投影（512→128/头，仅在 latent 上做） |
| 同等显存下并发序列数 ↑ | 实现复杂：必须区分"prefill 走物化 / decode 走吸收"两种 kernel |

decode 是**显存带宽受限**（每生成一个 token 要把整个 cache 读一遍），所以"用少量算力换 70 倍带宽"是稳赚的；
prefill 是算力受限，物化反而更直接。

### 2.5 一个容易记错的点

MLA 的**物化式**（先还原每头 k/v 再算注意力）缓存是 `128×(192+128)=40960`，**比同规模 MHA 的 32768 还大**
（因为 qk 头维是 192 而不是 128）。所以"MLA 省显存"这句话，严格说主语是**吸收式实现**；
物化式 MLA 只有模型质量收益，没有显存收益。

---

## 3. 源码位置

### 3.1 官方推理实现 `inference/model.py`（本仓库 vendor/model.py，421 行）

| 位置 | 内容 |
|---|---|
| `model.py:19-52` `ModelArgs` | MLA 超参：`q_lora_rank / kv_lora_rank / qk_nope_head_dim / qk_rope_head_dim / v_head_dim` |
| `model.py:195-228` `class MLA.__init__` | 全部权重定义，见下方逐行对应 |
| `model.py:208-213` | Q 的两条路：`q_lora_rank=0` 时直接 `wq`；否则 `wq_a → q_norm → wq_b`（Q 也低秩压缩） |
| `model.py:214` | `self.wkv_a = Linear(dim, kv_lora_rank + qk_rope_head_dim)` ← **一次下投影同时产出 latent 与 k_pe** |
| `model.py:215` | `kv_norm = RMSNorm(kv_lora_rank)`（只 norm latent，不 norm k_pe） |
| `model.py:216` | `self.wkv_b = ColumnParallelLinear(kv_lora_rank, n_heads*(qk_nope+v_head))` ← 待吸收的上投影 |
| `model.py:217` | `self.wo = RowParallelLinear(n_heads*v_head_dim, dim)` |
| `model.py:223-228` | **两种缓存形态**：naive 分 `k_cache`/`v_cache`；absorb 分 `kv_cache`(512)/`pe_cache`(64) |
| `model.py:230-269` `MLA.forward` | 统一在 forward 里按 `attn_impl` 分支 |
| `model.py:240-242` | `kv = wkv_a(x)` 后 `split` 成 `(latent, k_pe)`，然后 `k_pe` 单独过 RoPE |
| `model.py:243-251` | **naive 分支**：`wkv_b(kv_norm(kv))` 还原每头 k_nope/v，拼上 k_pe 后写普通 cache |
| `model.py:252-259` | **absorb 分支**：先 `wkv_b.weight` reshape 成 `(heads, nope+v, kv_lora)`；`q_nope` 左乘 `W_UK`；latent 与 k_pe 分别写两个 cache；分数 = latent 项 + 位置项 |
| `model.py:265-267` | absorb 的输出：先 `einsum` 对 latent 加权求和，再右乘 `W_UV`（`wkv_b[:, -v_head_dim:]`） |
| `model.py:13-17` | 全局开关 `attn_impl: Literal["naive","absorb"] = "absorb"`（模块级变量，全进程一份，不是 per-layer 配置） |

### 3.2 HF 集成实现 `modeling_deepseek.py`（vendor/modeling_deepseek.py）

| 位置 | 内容 |
|---|---|
| `modeling_deepseek.py:627-695` `class DeepseekV3Attention.__init__` | 与官方一一对应但改了名字 |
| `modeling_deepseek.py:661-667` | `q_a_proj / q_a_layernorm / q_b_proj` ↔ 官方 `wq_a / q_norm / wq_b` |
| `modeling_deepseek.py:669-673` | `kv_a_proj_with_mqa` ↔ 官方 `wkv_a`（输出 512+64，"with_mqa" 就是 k_pe 那支） |
| `modeling_deepseek.py:675-680` | `kv_b_proj` ↔ 官方 `wkv_b` |
| `modeling_deepseek.py:780-788` | 每步都还原 `k_nope / value_states`（**物化式**） |
| `modeling_deepseek.py:809-813` | 写进 `past_key_value` 的是完整 k(192)/v(128)，**不是 576 维 latent** |

**结论**：这份 HF 实现拿不到 MLA 的显存收益（cache 是 40960/token/层，比 MHA 还大 25%）。
生产推理要这个收益，得靠 vLLM / SGLang 的专用 MLA 后端（据其文档，cache 布局是 576 维 latent、decode 做吸收；
**这条本轮未实测，阶段 3 读推理栈时去核**）。这也是"读论文说省 93%、自己用 transformers 一跑发现没省"的常见误会来源。

### 3.3 配置数值（`vendor/config_671B.json`）

    kv_lora_rank=512, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128,
    num_attention_heads=128, q_lora_rank=1536, num_hidden_layers=61, hidden_size=7168

---

## 4. 可运行的最小验证

三个脚本，不需要 GPU、不需要下载任何权重（M1/16GB 即可跑完，总耗时 < 10 秒）：

```bash
cd ~/sd/deepseek-study
python3 experiments/02-mla/01_mla_absorb_equiv.py   # 吸收 ≡ 朴素（用官方 model.py 本身）
python3 experiments/02-mla/02_cache_math.py         # 576 vs 32768 的内存账
python3 experiments/02-mla/03_param_table.py        # 671B/36.6B 参数量复核
```

### 4.1 实验 01：吸收是恒等变换（最强证据）

直接 `import` 官方 `vendor/model.py` 里的 `MLA`（不重写实现），用极小配置建两个实例：
一个 `attn_impl="naive"`（物化 k/v），一个 `"absorb"`（只缓存 latent），灌同一份权重，
跑 6-token prefill + 2 步 decode：

```
[naive]  k_cache (2,32,4,24) + v_cache (2,32,4,16) → 每 token 1.25 KiB
[absorb] kv_cache (2,32,16) + pe_cache (2,32,8)     → 每 token 0.19 KiB
prefill  : max|naive-absorb| = 3.725e-09
decode@6: max|naive-absorb| = 1.863e-09
decode@7: max|naive-absorb| = 2.328e-09
```

误差在 float32 舍入级别 ⇒ **吸收不是近似**。

踩坑记录（都是真跑出来的）：
1. `model.py` 顶部 `from kernel import act_quant, weight_dequant, fp8_gemm` 是 FP8/Triton 专用；
   bf16/fp32 路径不会调用，脚本里用一个抛错的桩模块即可，无需 CUDA。
2. 官方代码**不做权重初始化**（全是 `torch.empty`，等 checkpoint 覆盖）。不手动填数会读到 nan/inf。
3. `attn_impl` 是模块级全局量，**forward 时也读它** ⇒ 同一进程里两个实例不能各用各的实现，
   调用前必须切回对应值。
4. MLA 的 score 布局是 `(batch, seqlen, heads, kv)`（`einsum "bshd,bthd->bsht"` 的 `h` 在第 3 维），
   所以官方那套 2D 因果 mask `(L,L)` 经 `mask.unsqueeze(1)` 后正好广播成 `(1,L,1,L)`；
   我一开始按 `(b,h,q,k)` 的直觉传 3D mask 直接报错。

### 4.2 实验 02：内存账

```
方案                            元素/token/层     字节/token/层    KiB/token(全 61 层)
V3 吸收式 MLA                           576           1152              68.6
V3 物化式 MLA(naive)                  40960          81920            4880.0
同规模 MHA(128 头)                     32768          65536            3904.0
同规模 GQA(8 组)                        2048           4096             244.0
```

- 128K 上下文单条序列：吸收式 **8.58 GiB**，同规模 MHA **488 GiB**，GQA-8 **30.5 GiB**
- 吸收式相对 MHA：**56.9x** 更小；相对物化式 MLA：**71.1x**；相对 GQA-8：**3.56x**
- 注意：576 与头数无关，所以头越多，MLA 的相对优势越大

### 4.3 实验 03：参数量复核（顺带验证我理解的结构对不对）

```
主模型总量   解析 671.03B  vs 官方 671.00B   +0.00%
每 token 激活 解析  36.63B  vs 官方  36.60B   +0.07%
MTP 模块     解析  11.61B  vs 官方  11.50B   +0.96%（差的主要是 eh_proj 0.10B）
16B 版       解析  15.71B  vs 公开  15.70B   +0.04%（激活 2.45B vs 2.4B）
```

解析式能对到千分之一，说明 MLA/MoE 的结构、层数、专家数、路由器形状都对上了。
其中单层注意力 187.11 M、单层 MoE 11320.16 M —— **MoE 占 97%，注意力只占 1.7%**。

---

## 5. 为什么"DeepSeek 便宜"（这个主题能回答的部分）

1. **每 token 只动 36.6B 参数**（671B 的 5.5%）→ 算力按稠密 37B 级付，能力按 671B 级拿。
2. **KV cache 68.6 KiB/token**（全 61 层）→ 128K 上下文 8.58 GiB，单卡能同时装更多序列 → 批更大、单位 token 成本更低。
3. 代价是**通信和调度的复杂度**（专家并行、all-to-all），这部分是阶段 4 的内容。

---

## 6. 3 个自测问题

1. **位置支**：如果把 64 维 `k_pe` 去掉、把 RoPE 直接作用在 512 维 latent 上，会破坏哪一步代数推导？
   为什么"吸收"必须要求键是"静态矩阵 × 缓存向量"？
2. **等价性边界**：`q_nope·(W_UK c) = (q_nope W_UK)·c` 这个等式在什么情况下不成立或不再精确？
   （提示：mask、缩放系数、fp8/bf16 混合精度、softmax 前后的数值范围）
3. **实现差异**：`modeling_deepseek.py` 的 cache 为什么是 40960 而不是 576？
   改用 vLLM 的 MLA 后端后，prefill 和 decode 分别该走哪一种形式，为什么？

---

## 7. License / 时效提醒

- **代码** `LICENSE-CODE` = MIT（可商用、可改、需保留版权声明）。
- **权重** `LICENSE-MODEL` = **DeepSeek License Agreement v1.0**（不是 MIT！）：
  - 商用被允许（README 原文："DeepSeek-V3 series (including Base and Chat) supports commercial use"）
  - 但有 **use-based restrictions**（Attachment A 的禁止用途），分发模型/衍生品时必须：
    把同样的使用限制写进你的协议（第 4.a 条）、保留所有版权与署名（第 4.d 条）、
    衍生模型必须沿用同等限制（序言）。
  - 第 7 条还保留了"远程限制违规使用"的权利 —— 这类条款是否可执行，商用前建议让法务过一遍。
  - **结论：读代码、学习、内部实验没问题；对外分发权重或做商业产品前，必须单独核 `LICENSE-MODEL`。**
- **版本时效**：本笔记基于 2026-12-02 快照（HF sha `e815299b`，HF 侧 2025-03-27 更新）。
  仓库地图里 GitHub 侧显示 2025-08-28 有更新；若你要引用具体行号，先确认快照未变
  （`shasum -a 256 experiments/02-mla/vendor/model.py` 应等于 `SOURCE.md` 里记录的值）。
- 顺带一个**文档不一致**（不是我的计算错）：V3 `README.md` 说"HF 上 685B = 671B 主模型 + 14B MTP"，
  但同仓库 `README_WEIGHTS.md` 写 MTP 是"11.5B 独有参数"，我的解析式算出 11.61B。
  三个数字对不上，引用"14B MTP"时要小心。
