# 00 · 交接文档

- 建立：2026-12-02
- 来源：一次深度调研会话（已完成 GitHub 全量仓库采集 + 架构梳理 + 学习路线设计）
- 用途：把「零散认知」交接成一个可独立推进的工程

## 1. 交接摘要

**已完成的事**：

| # | 产出 | 位置 |
|---|---|---|
| 1 | DeepSeek 官方组织 47 个仓库全量清单（语言 / License / Stars / 更新时间 / 描述） | docs/01-repo-map.md |
| 2 | 五层架构划分（模型 / 推理 / 训练并行 / Kernel / 数据与运行时） | 本文第 3、4 节 + 架构图 |
| 3 | 推理链路图 + 训练链路图 + 分层速查表 | docs/assets/deepseek-arch.png |
| 4 | 训练时 vs 使用时对照 | 本文第 4 节 |
| 5 | 五阶段学习路线（含验收问题） | docs/02-learning-plan.md |

**还没做的事**：没有跑过任何模型、没有读过 model.py 源码、没有做实验。**本工程从阶段 0 开始。**

## 2. 关键事实（速记）

- 开源主体：GitHub 组织 deepseek-ai，**47 个公开仓库**（2026-12-02 采集）
- 代码许可：**绝大多数 MIT / Apache-2.0**
- 模型权重：另有 Model License，**商用前必须核对**
- 覆盖范围：**全栈**（模型 + 推理框架 + 训练并行组件 + Kernel + 存储 + Agent 运行时）
- 昇腾适配：DeepEP-Ascend / DeepGEMM-Ascend / clangd-ascend（国产算力生态）
- 最热仓库：deepseek-harness（约 29 万 stars）、DeepSeek-V3（约 10.5 万）、DeepSeek-R1（约 9.2 万）

## 3. 架构图

![架构图](assets/deepseek-arch.png)

三张图：
1. **推理链路（使用时）**：应用 → 服务 → 解码优化 → 模型 → Kernel → 硬件 → 存储
2. **训练链路（训练时）**：数据 → 预训练 → 并行通信 → 后训练 → 产出
3. **每层对应仓库速查表**

## 4. 训练时 vs 使用时（最重要的区分）

| 维度 | 训练时 | 使用时 |
|---|---|---|
| 计算 | 前向 + 反向 + 优化器 | 只做前向 |
| 显存 | 权重 + 梯度 + 优化器状态 + 激活 | 权重 + KV cache |
| 瓶颈 | 通信（all-to-all）、显存 | 延迟、吞吐、成本 |
| 并行 | DualPipe + DeepEP + EPLB | TP / EP 推理、批处理 |
| 框架 | 自研训练框架（**未开源**） | DeepInfer / vLLM / SGLang（开源） |
| 复用 | model.py 前向定义 | 同左 |

**一句话**：训练是「把模型造出来」，推理是「把模型用起来」。

## 5. 学习路线（详见 02-learning-plan.md）

    阶段 0  环境与仓库地图        1 天
    阶段 1  R1：RL 推理与蒸馏      1 天
    阶段 2  V3：MLA / MoE / MTP   3 天   ← 核心
    阶段 3  推理栈与 DSA           5 天
    阶段 4  训练 infra 组件（选）   1-2 周
    阶段 5  Harness / Agent        随时

**建议先做阶段 2**（V3 结构是理解一切的地基），阶段 0/1 可以快速过。

## 6. 环境与前置

| 项 | 要求 | 说明 |
|---|---|---|
| 读代码 | 无 GPU 也可 | 只需要 Python 环境 + 编辑器 |
| 跑小模型 | 单机 16-24GB 显存（或 CPU 慢跑） | R1-Distill-Qwen-7B（4bit 量化可 8GB） |
| 跑旗舰 | 多卡 H100/H800 | **不建议本地尝试**（671B MoE） |
| 工具 | Ollama / vLLM / transformers | 阶段 0 装好 |

**原则**：**先读后跑，先小后大**。不要一上来尝试跑 671B。

## 7. 边界与风险

| 边界 | 说明 |
|---|---|
| 不追训练主框架 | DeepSeek 训练调度/优化器/数据管线**未开源**，只看组件设计思想 |
| 不跑旗舰模型 | 671B MoE 需要集群，成本极高 |
| 注意 License | 权重商用前核对 Model License |
| 注意时效 | 仓库会更新，docs/01-repo-map.md 有采集日期，半年后需重采 |

## 8. 目录约定

- 笔记：notes/NN-主题.md（NN 与阶段号对齐）
- 实验：experiments/NN-主题/（脚本 + 结果 + README 说明如何复现）
- 每个实验必须有：目的 / 命令 / 结果 / 结论 四段

## 9. 新会话交接 Prompt（直接粘贴）

> 我在做一个 DeepSeek 开源全栈学习工程，目录是 ~/sd/deepseek-study。
> 请先读 docs/00-handover.md、docs/01-repo-map.md、docs/02-learning-plan.md，了解已完成的调研和路线。
> 然后按 docs/02-learning-plan.md 的阶段推进，一次只深入一个主题；每个主题输出：机制讲解 + 源码位置（文件/函数）+ 可运行的最小验证 + 3 个自测问题。
> 不要跳过阶段 2（V3 结构）。遇到 License 或版本时效问题要提醒我。

## 10. 参考链接

- GitHub 组织：https://github.com/deepseek-ai
- Hugging Face：https://huggingface.co/deepseek-ai
- DeepSeek-V3 论文：arXiv 2412.19437
- DeepSeek-R1 论文：arXiv 2501.12948
- DeepSeekMath（GRPO）：arXiv 2402.03300
- DeepSeek-V2（MLA）：arXiv 2405.04434
- DeepSeek-Coder-V2：arXiv 2406.11931
