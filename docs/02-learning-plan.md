# 02 · 学习计划（五阶段）

原则：**先读后跑，先小后大；每阶段有产出和验收问题。**

## 阶段 0 · 环境与地图（1 天）

**目标**：能说清五层架构，环境能跑通一个 7B 蒸馏模型。

| 动作 | 具体 |
|---|---|
| 通读 | docs/00-handover.md、docs/01-repo-map.md |
| 环境 | 安装 Python 3.10+、transformers、vLLM 或 Ollama |
| 跑通 | Ollama 拉 deepseek-r1:7b（或蒸馏版），完成一次对话 |
| 产出 | notes/00-环境与地图.md：五层架构默写 + 跑通截图 |

**验收问题**：
1. 推理链路从应用到硬件有哪几层？
2. 训练时和推理时最大的三个差别？
3. 哪个仓库是 Agent 运行时？

## 阶段 1 · R1：RL 推理与蒸馏（1 天）

**目标**：讲清 R1-Zero / R1 / 蒸馏三者的差别与训练信号。

| 动作 | 具体 |
|---|---|
| 读 | DeepSeek-R1 仓库 README + 模型卡 + 论文（arXiv 2501.12948）核心章节 |
| 记 | R1-Zero（纯 RL，无 SFT）→ R1（冷启动 + RL + 拒绝采样）→ 蒸馏（用 R1 生成数据训小模型） |
| 产出 | notes/01-R1.md：三者对比表 + 为什么蒸馏有效 |

**验收问题**：
1. R1-Zero 的可验证奖励怎么设计？为什么不用 PRM？
2. 冷启动数据解决什么问题？
3. 蒸馏和 RL 的本质差别是什么？

## 阶段 2 · V3 结构：MLA / MoE / MTP（3 天）★核心

**目标**：读懂 model.py，能讲清"为什么 DeepSeek 便宜"。

| 动作 | 具体 |
|---|---|
| 读 | DeepSeek-V3 仓库 model.py / config.json / inference 目录 |
| 重点 1 | **MLA**：KV cache 压缩（低秩联合压缩），为什么比 MHA/GQA 省显存 |
| 重点 2 | **MoE**：路由（top-k）、无辅助损失负载均衡、专家并行 |
| 重点 3 | **MTP**：多 token 预测，训练时加速、推理可做投机解码 |
| 动手 | 用 transformers 加载小模型（V2-Lite 或 R1-Distill），打印 per-layer 参数量 |
| 产出 | notes/02-V3结构.md：MLA/MoE/MTP 各一段 + 参数量估算表 |

**验收问题**：
1. MLA 把 KV cache 压到什么程度？代价是什么？
2. 无辅助损失的负载均衡怎么做？和传统 aux loss 的区别？
3. MTP 在训练和推理里分别有什么用？

## 阶段 3 · 推理栈与 DSA（5 天）

**目标**：讲清在线服务的性能优化链路。

| 动作 | 具体 |
|---|---|
| 读 | DeepInfer 架构（调度、continuous batching、KV 管理） |
| 读 | DeepSpec（投机解码：草稿模型 + 验证） |
| 读 | DeepSeek-V3.2-Exp 的 DSA + DeepSelect（TopK kernel） |
| 动手 | 用 vLLM 起服务，测 batch=1 vs batch=16 的吞吐与延迟 |
| 产出 | notes/03-推理栈.md：延迟/吞吐/成本三者的关系 + 实测数据 |

**验收问题**：
1. continuous batching 解决什么问题？
2. 投机解码在什么场景收益最大？什么场景会亏？
3. DSA 为什么能降长上下文成本？

## 阶段 4 · 训练 infra 组件（选，1-2 周）

**目标**：能讲清 MoE 训练的通信与负载问题，不要求复现。

| 读 | 重点理解 |
|---|---|
| DualPipe | 双向流水：怎么把计算和通信重叠 |
| DeepEP | 专家并行 all-to-all：为什么是瓶颈 |
| EPLB | 专家负载不均：怎么动态重排 |
| DeepGEMM | FP8 GEMM + 细粒度 scaling |
| 3FS / smallpond | 训练数据与 checkpoint 的存储与处理 |

**产出**：notes/04-训练infra.md：每个组件"解决什么问题 + 一句话原理"

**验收问题**：
1. MoE 训练为什么通信是瓶颈？
2. FP8 训练的精度怎么保？
3. 专家负载不均会导致什么后果？

## 阶段 5 · Harness / Agent（随时）

**目标**：理解 Agent 运行时怎么把模型变成产品。

| 读 | deepseek-harness（TypeScript，插件化）、dsh-superagent-prototype、awesome-deepseek-agent |
| 动手 | 写一个最小插件/工具，接入 harness |
| 产出 | notes/05-harness.md |

**验收问题**：
1. "Everything is a Plugin" 具体指什么？
2. Agent 运行时的会话状态机包含哪些状态？
3. 工具调用失败时怎么恢复？

## 面试输出物（每阶段顺手积累）

- 3 分钟讲清 DeepSeek 全栈架构
- 1 分钟讲清 MLA 为什么省显存
- 1 分钟讲清 R1 的训练信号
- 1 分钟讲清 MoE 训练的通信瓶颈
