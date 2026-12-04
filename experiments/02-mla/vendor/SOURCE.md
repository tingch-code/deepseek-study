# vendor/ 来源与许可（DeepSeek-V3 源码快照）

- 采集时间：2026-12-02
- 采集方式：https://hf-mirror.com/deepseek-ai/DeepSeek-V3/resolve/main/<path>
  （github.com / huggingface.co 在本机直连超时；hf-mirror 可达，内容与 HF 仓库一致）
- 仓库：`deepseek-ai/DeepSeek-V3`，HF repo sha `e815299b0bcbac849fa540c768ef21845365c9eb`，HF 侧最后更新 2025-03-27

## 文件清单与校验和（sha256）

| 文件 | 上游路径 | sha256 |
|---|---|---|
| `model.py` | `inference/model.py` | `123a476dfd6b18c17869cacf02800236bed701000ef620d36b81c577ddcabdd5` |
| `modeling_deepseek.py` | `modeling_deepseek.py` | `eb6d535742061cf9da7a4232ecfe2f089d5ce20080afc5d2181e9d70ec4af8a4` |
| `config.json` | `config.json` | `cbf0b95dc614de208a109bb5fd4e7eed11385e9c68411d2c17db5319443035d9` |
| `config_671B.json` | `inference/configs/config_671B.json` | `d21d797509598ffaa7c22686abdf3a94e38f31a6193dc158fffe0a6fb6ef5010` |
| `config_16B.json` | `inference/configs/config_16B.json` | `610c665cf8e1fb0cdf9f2ab68833c1490cef7b1ef8cc8476a035b8ae38522179` |
| `README.md` | `README.md` | `3739763a851074c810f1565f9823956f3a095231f8c591dd3c254581bdd3cf08` |
| `README_WEIGHTS.md` | `README_WEIGHTS.md` | `17b085cd286a4a13b7ed98797e8258813c4fa660f82606e5d126330f2ae5253b` |
| `LICENSE-CODE` | `LICENSE-CODE` | `1c8f573e830ca9b3ebfeb7ace1823146e22b66f99ee223840e7637c9e745e1c7` |
| `LICENSE-MODEL` | `LICENSE-MODEL` | `ccfee4895df06bcab524151c278e8dde88bbe76165a24ecbcbcf9fafd71fd2b3` |
| `tree.json` | `https://hf-mirror.com/api/models/deepseek-ai/DeepSeek-V3` | `451deeb2217fd923fc11c8163ceaad17afa86f62931e8c76abca9b4290214d08` |

## 许可（两套，别混）

- **代码**（`model.py`、`modeling_deepseek.py` 等）：**MIT**，见 `LICENSE-CODE`。
  可商用、可修改、可再分发，需保留版权与许可声明。
- **模型权重**：**DeepSeek License Agreement v1.0**，见 `LICENSE-MODEL`。**不是 MIT。**
  商用被允许（官方 README："DeepSeek-V3 series (including Base and Chat) supports commercial use"），
  但带 use-based restrictions，且分发模型/衍生品时有义务（写入同等使用限制、保留署名、衍生品沿用限制）。
  对外分发或做商业产品前请单独核对原文。

## 更新快照的方式

```bash
cd experiments/02-mla/vendor
curl -sL -o model.py https://hf-mirror.com/deepseek-ai/DeepSeek-V3/resolve/main/inference/model.py
shasum -a 256 model.py   # 与上表比对；变了就说明上游有更新，笔记里的行号需要复核
```
