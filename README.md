# deepseek-study

DeepSeek 开源全栈学习工程（独立于其他项目）。

## 目标（三个可验收）

1. **能讲清**：Draw / 讲清 DeepSeek 的五层架构（模型 / 推理 / 训练并行 / Kernel / 数据与运行时），每层能说出对应仓库与作用。
2. **能跑通**：本地跑通一个蒸馏模型（R1-Distill-Qwen-7B），并完成一次带工具调用的对话。
3. **能改一处**：读懂 V3 的 model.py 中 MLA / MoE 前向，能改一处配置（如 top-k experts）并解释影响。

## 目录

    docs/           交接文档、仓库地图、学习计划
    docs/assets/    架构图等图片资产
    notes/          每个阶段的学习笔记（命名：NN-主题.md）
    experiments/    可运行的最小实验（脚本 + 结果）
    scripts/        辅助脚本（环境检查、下载、评测）

## 许可与第三方来源

- 本仓库自有内容（笔记、网页、脚本）：**未声明开源许可**，仅个人学习使用。
- `experiments/02-mla/vendor/` 是 DeepSeek-V3 官方源码快照：
  - 代码为 **MIT**（`vendor/LICENSE-CODE`）
  - 模型权重另受 **DeepSeek License Agreement v1.0** 约束（`vendor/LICENSE-MODEL`）——不是 MIT
  - 快照来源、sha256 与更新方式见 `vendor/SOURCE.md`
- 本仓库**不包含任何模型权重**，也从未下载或运行 671B 模型。

## 从这里开始

1. 读 docs/00-handover.md（交接摘要 + 边界 + 新会话 Prompt）
2. 看 docs/01-repo-map.md（47 个仓库分组清单）
3. 按 docs/02-learning-plan.md 推进

## 进度

| 阶段 | 主题 | 状态 |
|---|---|---|
| 0 | 环境与仓库地图 | 地图已整理；环境体检完成（scripts/env_check.py）。**2026-12-02 决定：不装 ollama/不部署模型，先读结构**，7B 对话验收延后 |
| 1 | R1：RL 推理与蒸馏 | 未开始 |
| 2 | V3 结构：MLA / MoE / MTP | 进行中：**MLA 已完成** → notes/02-V3-MLA.md；待 MoE、MTP |
| 3 | 推理栈：DeepInfer / DeepSpec / DSA | 未开始 |
| 4 | 训练 infra 组件（选） | 未开始 |
| 5 | Harness / Agent | 未开始 |

## 可交互图解（网页）

**在线版：https://tingch-code.github.io/deepseek-study/**（GitHub Pages，手机也能开）

```bash
open web/index.html      # 本地离线版：纯静态单文件，不需要装任何东西
```

**web/index.html** —— 「一次 DeepSeek 请求的全链路」11 站可交互图解：

- 每一站回答五件事：①谁在处理 ②进来的是什么 ③出去变成了什么 ④起什么作用 ⑤为什么这么干
- 顶部「这一刻 → 操作 → 下一刻」的流转条，一眼看清数据在这一跳里被做了什么变换
- 右侧「数据此刻长这样」：文本变 token 芯片、KV 缓存逐层点亮、KV 跨机搬运动画、decode 循环打字机
- **所有缩写都有批注**：正文里蓝色虚线词悬停即看「全称 + 中文 + 一句话」，点开右上角「术语表」可搜索 62 条
- **两个「放大镜」逐步演示**（在第 6 站「Prefill 计算」和「Decode 循环」里点按钮）：
  - **Q / K / V 到底是什么**（两个版本，弹窗左上角切换）：
    - **通俗版（8 步，推荐先看）**：不谈矩阵、不谈维度、不谈缓存，只讲"一个词被问了三个问题"
    - **工程版 · 带数字（12 步）**：查表 → 投影 → 真实数字 → 4×4 权重矩阵 → 多头 → 出词链路 → MLA
  - **专家（Expert）与专家并行（EP）**（7 步）：专家是 3 个矩阵 → 44 MB 一笔账 → 256 选 8 路由 → 合并 → "是什么专家" → EP64 怎么分卡 → 为什么值
- 自动播放 / ← → 切换 / 空格暂停

## 笔记索引

| 笔记 | 内容 |
|---|---|
| notes/00-全链路-服务拓扑.md | **全链路总图**：Harness → Entrypoint → Prefill/Decode 池 → KV 存储 → kernel → GPU；为什么有这么多服务 |
| notes/02-V3-MLA.md | MLA：低秩 latent 压缩 + 解耦 RoPE + 吸收等价性；KV cache 576 vs 32768；参数复核 |
| notes/术语表.md | 62 个缩写的「全称 / 中文 / 一句话」，按请求流经顺序分组（网页批注的数据源） |
| notes/02c-概念-QKV与专家.md | QKV 三步公式 + 专家是 3 个矩阵（44 MB）+ 路由与专家并行，附源码行号 |

对应实验：`experiments/02-mla/`（3 个脚本，CPU 可跑，无需下载权重）
环境体检：`python3 scripts/env_check.py`
