# DeepSeek 开源仓库地图（自动生成）

- 采集时间：2026-12-02
- 采集方式：GitHub API `orgs/deepseek-ai/repos`（共 47 个仓库）
- 许可：以 API 返回的 license.spdx_id 为准；**该字段只代表代码**，模型权重另有 Model License，商用前必须逐个核对（见文末「许可校正」）

## 模型（权重与结构）

| 仓库 | 语言 | License | Stars | 最近更新 | 说明 |
|---|---|---|---|---|---|
| DeepSeek-LLM | Makefile | MIT | 7292 | 2024-02-04 | DeepSeek LLM: Let there be answers |
| DeepSeek-V2 | - | MIT | 5055 | 2024-09-25 | DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Mod |
| DeepSeek-V3 | Python | MIT | 104950 | 2025-08-28 | - |
| DeepSeek-V3.2-Exp | Python | MIT | 1685 | 2025-11-18 | - |
| DeepSeek-R1 | - | MIT | 92055 | 2025-06-27 | - |
| DeepSeek-Math | Python | MIT | 3519 | 2024-04-15 | DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Mode |
| DeepSeek-Math-V2 | Python | Apache-2.0 | 1629 | 2025-12-01 | - |
| DeepSeek-Coder | Python | MIT | 24412 | 2025-11-11 | DeepSeek Coder: Let the Code Write Itself |
| DeepSeek-Coder-V2 | - | MIT | 7044 | 2025-11-11 | DeepSeek-Coder-V2: Breaking the Barrier of Closed-Source Models in Code Intellig |
| DeepSeek-Prover-V1.5 | Python | MIT | 599 | 2024-08-16 | - |
| DeepSeek-Prover-V2 | - | NOASSERTION | 1332 | 2025-07-18 | - |
| DeepSeek-VL | Python | MIT | 4196 | 2024-04-24 | DeepSeek-VL: Towards Real-World Vision-Language Understanding |
| DeepSeek-VL2 | Python | MIT | 5419 | 2025-02-26 | DeepSeek-VL2: Mixture-of-Experts Vision-Language Models for Advanced Multimodal  |
| Janus | Python | MIT | 17774 | 2025-02-01 | Janus-Series: Unified Multimodal Understanding and Generation Models |
| DeepSeek-OCR | Python | MIT | 24207 | 2026-01-27 | Contexts Optical Compression |
| DeepSeek-OCR-2 | Python | Apache-2.0 | 3568 | 2026-02-03 | Visual Causal Flow |
| Engram | Python | Apache-2.0 | 4849 | 2026-01-14 | Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Languag |
| DreamCraft3D | Python | MIT | 3048 | 2025-04-22 | [ICLR 2024] Official implementation of DreamCraft3D: Hierarchical 3D Generation  |
| ESFT | Python | MIT | 759 | 2025-05-22 | Expert Specialized Fine-Tuning |
| DeepSeek-MoE | Python | MIT | 2006 | 2024-01-16 | DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Langua |

## 推理与解码

| 仓库 | 语言 | License | Stars | 最近更新 | 说明 |
|---|---|---|---|---|---|
| DeepInfer | Python | Apache-2.0 | 26880 | 2026-12-01 | DeepInfer: High-performance, large-scale inference framework for DeepSeek models |
| DeepSpec | Python | MIT | 7345 | 2026-07-09 | DeepSpec: a full-stack codebase for training and evaluating speculative decoding |
| DeepSelect | C++ | MIT | 561 | 2026-11-26 | DeepSelect: TopK kernels for DeepSeek Sparse Attention (DSA) and Samplers |

## 训练并行与通信

| 仓库 | 语言 | License | Stars | 最近更新 | 说明 |
|---|---|---|---|---|---|
| DeepEP | Cuda | MIT | 10490 | 2026-11-27 | DeepEP: an efficient expert-parallel communication library |
| DeepEP-Ascend | C++ | NOASSERTION | 360 | 2026-11-27 | A high-performance communication library for machine learning training and infer |
| EPLB | Python | MIT | 1486 | 2025-03-24 | Expert Parallelism Load Balancer |
| LPLB | Python | MIT | 555 | 2025-11-19 | An early research stage expert-parallel load balancer for MoE models based on li |
| DualPipe | Python | MIT | 3042 | 2026-01-14 | A bidirectional pipeline parallelism algorithm for computation-communication ove |
| profile-data | - | NOASSERTION | 1212 | 2025-03-21 | Analyze computation-communication overlap in V3/R1. |

## Kernel / 编译

| 仓库 | 语言 | License | Stars | 最近更新 | 说明 |
|---|---|---|---|---|---|
| FlashMLA | C++ | MIT | 13323 | 2026-11-28 | FlashMLA: Efficient Multi-head Latent Attention Kernels |
| DeepGEMM | Cuda | MIT | 9251 | 2026-11-26 | DeepGEMM: clean and efficient BLAS kernel library on GPU |
| DeepGEMM-Ascend | C++ | MIT | 671 | 2026-11-26 | DeepGEMM-Ascend: clean and efficient matrix multiplication kernel library for Hu |
| TileKernels | Python | MIT | 2106 | 2026-11-27 | A kernel library written in tilelang |
| DeepJIT | C++ | MIT | 482 | 2026-11-27 | A lightweight library for xPU kernel JIT compilation |
| clangd-ascend | C++ | NOASSERTION | 41 | 2026-09-29 | Clangd for Ascend for Code Lint & Code Completion |

## 数据 / 存储

| 仓库 | 语言 | License | Stars | 最近更新 | 说明 |
|---|---|---|---|---|---|
| 3FS | C++ | MIT | 10532 | 2026-11-28 |  A high-performance distributed file system designed to address the challenges o |
| smallpond | Python | MIT | 5040 | 2025-03-05 | A lightweight data processing framework built on DuckDB and 3FS. |
| open-infra-index | - | CC0-1.0 | 8144 | 2025-05-15 | Production-tested AI infrastructure tools for efficient AGI development and comm |

## Harness / Agent / 生态

| 仓库 | 语言 | License | Stars | 最近更新 | 说明 |
|---|---|---|---|---|---|
| deepseek-harness | TypeScript | MIT | 289710 | 2026-11-28 | DeepSeek Harness: Everything is a Plugin. |
| chat-demo | TypeScript | MIT | 5589 | 2026-11-24 | Chat Demo |
| dsh-superagent-prototype | TypeScript | MIT | 24982 | 2026-11-03 | Towards a More Autonomous Agent System |
| dsh-libreoffice-kit | JavaScript | MPL-2.0 | 233 | 2026-12-01 | An internal component used by DeepSeek Harness |
| dsh-node-addon-require-builtin | C++ | MIT | 26 | 2026-10-12 | An internal component used by DeepSeek Harness |
| awesome-deepseek-integration | - | CC0-1.0 | 40093 | 2026-11-13 | Integrate the DeepSeek API into popular software |
| awesome-deepseek-agent | - | NOASSERTION | 6498 | 2026-09-17 | - |
| awesome-deepseek-coder | - | NOASSERTION | 846 | 2025-11-11 | A curated list of open-source projects related to DeepSeek Coder |
| deepseek-recipe | Rust | MIT | 2944 | 2026-10-19 | - |


## 许可校正（2026-12-02 核对）

GitHub API 的 `license` 字段只覆盖**代码**。模型仓库通常同时带两份许可，表里的 "MIT" 会被误读成"权重也能随便用"。

已实测核对的一例（DeepSeek-V3 HF 仓库，sha `e815299b`）：

| 对象 | 文件 | 实际许可 | 要点 |
|---|---|---|---|
| 代码 | `LICENSE-CODE` | MIT | 可商用/可改/可再分发，保留声明 |
| 权重 | `LICENSE-MODEL` | DeepSeek License Agreement v1.0 | 允许商用，但带 use-based restrictions；分发模型或衍生品须写入同等限制、保留署名，衍生品沿用限制；第 7 条保留远程限制权 |

**其他仓库本次未逐个核对**。凡是模型仓库（DeepSeek-LLM / V2 / R1 / Coder / VL / Math 等），
引用前都该先看仓库根目录有没有 `LICENSE-CODE` + `LICENSE-MODEL` 这类拆分；
本表的许可列只能当"代码许可"看。

另一处时效风险：本表采集于 2026-12-02，`最近更新` 列来自 GitHub API，
与 HF 仓库的更新时间**不是一回事**（V3：GitHub 侧 2025-08-28，HF 侧 2025-03-27）。
引用具体代码行号时，请以 `experiments/*/vendor/SOURCE.md` 里记录的 sha256 快照为准。
