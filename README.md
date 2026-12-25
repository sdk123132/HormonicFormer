# HormonicFormer: A Field-Theoretic Neural Framework (Abandoned)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Archived / Open Discussion](https://img.shields.io/badge/Status-Archived%20%2F%20Open%20Discussion-lightgrey.svg)]()
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

> **状态**：已停止主动开发（2026-06）。仓库保留为公开失败案例、理论笔记与可复现的对照实验记录。
> **最后校订**：2026-12-24（README 重写：说明可复现性边界、并入 2026-09-30 的目录校订、补入社区实验结论与新挑战规则）。

## 先读这一段：仓库当前的真实状态

**1. 主树里能直接运行的模型是视觉分类模型，不是语言模型。**
- `src/v1/hormonic_v6_fix/` 的 `HormonicFormer` 以 `patch_embed(images)` 开始，`config.yaml` 的数据集是 `fashion_mnist`，`scripts/train.py` 是图像分类训练脚本。
- 每个 `HormonicBlock` 内部仍含标准缩放点积注意力 `FieldAttention`（`models/hormonicformer_v3.py:282`，无 causal mask）；Hebbian 的 `G` 矩阵在 forward 中只取对角线 `G_mask.diag()` 做 0.1 倍缩放（第 400 行），非对角连接不参与 token 混合；扩散项系数 `D0·dt·n_steps ≈ 4e-4`。
- 因此“用场动力学替代 self-attention”只是最初的设计意图，**不是当前代码的事实**。
- `src/v2/` 是 CIFAR-10 / MLM 阶段的尝试代码。

**2. “WikiText-103 PPL 805 vs GPT-2 18”等语言实验数字无法由当前主树代码复现。**
- `archive/研究论文数据/experiment1_*.py` 里的 WikiText 脚本（包括名为 `HormonicFormerLM`、`SimpleLM` 的）实际都是 `nn.TransformerEncoderLayer` 包装，并非 HormonicFormer。
- `docs/HormonicFormer_完整数据汇总.txt` 记载 805 来自 “Run 4: Pure CGL, n_steps=1”，对应的可运行代码不在仓库中。
- GPT-2 的 PPL 18 是预训练模型、且规模/数据/分词条件不同，不能当作同条件对照。

**3. “把 WikiText-103 PPL 降到 100 以下请喝咖啡”的旧挑战已作废。**
- PR #1 中**不含任何训练的纯计数插值基线**已经达到验证 79.57 / 测试 75.42，门槛可被 n-gram 直接跨过（见下文“社区挑战（2026-12 修订）”）。

**4. 2026-12-24 的社区实验：PR #1（by @SunXT-0719）与本仓库独立复测（`experiments/rescue/`）**
- **PR #1**（[#1](https://github.com/sdk123132/HormonicFormer/pull/1)）：在历史长度方向做 CGL 扩散的可学习分布混合，WikiText-103 raw v1 / GPT-2 词表，3 种子，验证 PPL 49.22 ± 0.10、测试 44.83 ± 0.07。它**没有重训原 12 层模型**，改动全部隔离在 `experiments/order_field/`；它验证的是“可学习的长度轴分布重加权 + 局部 cache”这一混合方案，不能与原报告的 ~805 直接对比。
- **独立复测**（`experiments/rescue/`，完整报告见 [REPORT.md](experiments/rescue/REPORT.md)）：字符级 WikiText-2 / tinyshakespeare，0.86–1.20M 参数、严格因果、参数匹配对照、2 个种子。

| 轮次 | 候选 | 结果 |
|---|---|---|
| 第 1 轮 | 局部因果 CGL 混合器（无注意力） | 4.289 vs 参数匹配卷积 4.224，慢约 10× → 不通过 |
| 第 2 轮 A | 空洞（步长 1..128）因果 CGL | 崩溃到 PPL 9.233（同结构空洞卷积 4.327）→ 不通过 |
| 第 2 轮 B | CGL 场门控的 Hebbian 快权（门控线性注意力） | 固定 4000 步好 3.58%（两 seed 一致）；等算力 13000 步对照 4.141 反超 4.267 → 不通过 |

结论：在该规模下，CGL 场动力学没有超出“门控局部卷积 / 门控线性注意力”的独立贡献；Theorem 4 的稳态等价在有限 8–10 步内无法兑现。详见 [experiments/rescue/REPORT.md](experiments/rescue/REPORT.md)。

---

## What Is This?

**HormonicFormer** is an experimental neural framework inspired by the **Complex Ginzburg-Landau (CGL) field equation** — a reaction-diffusion PDE from non-equilibrium physics. The original intent was to derive sequence-mixing / plasticity mechanisms from field theory instead of designing attention empirically:

- **Phase** encodes positional / relational information
- **Amplitude** encodes feature magnitude
- **Diffusion (∇²)** provides local connectivity
- **Hebbian plasticity** was intended for adaptive long-range connectivity
- **Neuromodulation** was intended for global state-dependent modulation

（上述为设计意图；代码实际实现与意图的差距见开头“真实状态”。）

## 理论结果（Theorems，历史存档）

Six properties were derived and checked with SymPy / numerical simulation（脚本在 `archive/研究论文数据/`，如 `sympy_symbolic_verification.py`、`theorem1_alpha_sweep.py` … `theorem6_sensitivity_analysis.py`）：

1. **Theorem 1**: CGL limit-cycle attractor exists with capacity controlled by r* = √(α/β)
2. **Theorem 2**: Hebbian G matrix converges spectrally to data covariance
3. **Theorem 3**: Phase transition in Hebbian learning (regularization ↔ overfitting)
4. **Theorem 4**: CGL steady-state ≡ temperature-scaled softmax attention
5. **Theorem 5**: Rotation invariance of learned representations
6. **Theorem 6**: Approximate identifiability under parameter perturbation

注意：这些是理论/数值层面的验证，不等于模型在语言或视觉任务上有效。Theorem 4 只在**稳态**成立，而实际前向只有 8–10 个宏观步，远未到稳态。

## 历史实验结果（仅存档，当前主树无法直接复现）

> 以下数字来自 2026-06 之前的实验记录（`docs/HormonicFormer_完整数据汇总.txt`、`archive/` 下的日志与 JSON），不是当前代码的基线，且多数不是同条件对照。

| Task | HormonicFormer（历史记录） | 当时对照 | 备注 |
|------|----------------------|----------|------|
| WikiText-103 LM | PPL ~805 | GPT-2: PPL ~18 | 805 对应 “Run 4: Pure CGL, n_steps=1”，可运行代码不在主树；GPT-2 为预训练模型，非同条件 |
| CIFAR-10 | 35.08% | ResNet: 95%+ | 历史记录 |
| Adding Problem (LRA) | ~50% | Transformer: 99%+ | 接近随机猜测 |
| Copy Task (S=64) | 100% | Transformer: 100% | 打平，约 3× 慢 |
| Char LM (tiny) | PPL 5.68 | — | 玩具规模 |

**Ablation（Copy Task, S=64, 3 epochs，历史记录）**

| Component Removed | Accuracy | Δ vs Full |
|-------------------|----------|-----------|
| Full Model | 61.1% | — |
| No CGL Reaction (dt=0) | 25.9% | −35.2% |
| No Diffusion | 62.2% | +1.1% |
| No Hebbian | 75.2% | +14.1% |
| No E/I Balance | 71.3% | +10.2% |
| No Cross-Frequency | 78.6% | +17.5% |

**Hebbian warmup（历史记录，玩具 char LM）**：No Hebbian 5.68 / Always-on 6.23 / Hebbian Warmup（full → decay → off）3.42。未在正规规模复测。

**Complexity scaling（历史记录）**：S=128..1024 时 HormonicFormer 比当时写的 Transformer++ 快约 1.46–1.50×。
注意：前向里非对角 `G` 未参与计算，这一测量不代表“Hebbian 矩阵替代注意力”的效率优势。

## Project Structure（实际布局，2026-12-24 核对）

```
├── README.md
├── LICENSE
├── requirements.txt
├── docs/                                   # 论文草稿、理论全文、验证报告与数据汇总
│   ├── HormonicFormer_论文草稿.md
│   ├── hormonic_v7r3_complete.txt
│   ├── theory_v2_content.txt
│   ├── 论文B_HormonicFormer_完整规划.txt
│   ├── 三阶段验证方案.md / 实验报告.md
│   └── HormonicFormer_完整数据汇总.txt ...
├── src/
│   ├── v1/hormonic_v6_fix/                 # 主树中可运行的模型（Fashion-MNIST 视觉分类）
│   │   ├── models/hormonicformer_v3.py
│   │   ├── field/laplacian_dft.py
│   │   ├── scripts/train.py
│   │   └── config.yaml
│   └── v2/                                 # CIFAR-10 / MLM 阶段脚本
├── experiments/
│   ├── v1/训练报告/                         # 早期训练报告
│   ├── v2/runs/                            # 早期 tensorboard 事件
│   └── rescue/                             # 2026-12-24 可复现对照实验（README/REPORT/脚本/结果）
├── archive/
│   ├── 研究论文数据/                        # 定理验证脚本、历史实验脚本与 JSON（含 TransformerEncoder 版 WikiText 脚本）
│   ├── 第一代/                              # 早期代码与 HPC/视觉产物
│   └── 第二代/
└── theory/                                 # 早期理论草稿与素材（00–09）
```

（根目录没有旧版 README 写的 `论文草稿/` 与 `第一版/`；对应内容分别在 `docs/` 与 `archive/第一代/`。2026-09-30 已做过一次目录校订。）

## 如何运行 / Requirements

依赖见 `requirements.txt`：`torch >= 2.0`、`numpy`、`scipy`（定理数值验证）、`sympy`（符号验证）。

**可复现的对照实验（`experiments/rescue/`，字符级，CPU 线程限制 2，单卡即可）**

```powershell
# 数据：experiments/rescue/data/tinyshakespeare.txt 与 wikitext2_train.txt（后者由 HEAD:data/wikitext/wikitext2_train.txt 提取）
cd experiments/rescue
python rescue_lm.py --arms attn,cgl,conv_pm --seeds 0 --steps 4000 --eval_every 400 \
    --data data\wikitext2_train.txt --tag demo
python test_gla.py     # 分块 GLA 与逐 token 递推等价性 + 因果性检查
```
结果写入 `experiments/rescue/runs/results_<tag>.json`。详见 `experiments/rescue/README.md` 与 `REPORT.md`。

**原视觉模型（`src/v1/hormonic_v6_fix/`）**：入口为 `scripts/train.py`，配置 `config.yaml`（`dataset: fashion_mnist`）；需按原布局自行准备数据目录。

## 社区挑战（2026-12 修订）

旧规则“WikiText-103 PPL < 100 请喝咖啡”**已作废**：纯计数插值基线已是 79.57 / 75.42，门槛没有区分度。

新规则（面向任何想提交改良/分析的人）：

1. **分清类型**：明确你的工作是 (a) 修改原 `src/` 架构，还是 (b) 与原架构无关的新混合/记忆模块（社区实验）。两者都欢迎，但不得混称。
2. **必须报告对照**：同 tokenizer、同数据划分、同算力或同参数预算的强基线（至少包括：调好的 Kneser–Ney / 计数插值 + 局部 cache；同参数预算的 Transformer、因果深度卷积 MLP、门控线性注意力）。
3. **多种子**：≥2 个独立初始化，报告均值 ± 标准差；固定随机种子与评测脚本。
4. **等算力**：至少同时报告“固定步数”和“固定墙钟/固定 FLOPs”两种比较；只赢固定步数不算数。
5. **可复现**：提供代码、运行命令、逐次结果 JSON；不得覆盖/修改他人的实验目录。
6. **诚实标注边界**：说明哪些结论不成立（如未重训原模型、不同分词、不同规模）。

当前开放问题（按优先级）：

- **在线适应 / 测试时可塑性**：快权记忆、神经调质（DA/CB）、稳态（homeostatic）、STP 在分布漂移、持续学习、长上下文检索上是否有超出静态 LM 的价值？
- **相位进动作为位置编码**：可学习频率的复相位旋转（RoPE 类）能否改善长度外推？
- **幅值饱和作为温度/校准**：`(α − |ψ|²)ψ` 的饱和机制能否改善 OOD 校准、防止熵塌缩？
- **理论**：Theorem 4 的稳态收敛步数/误差界；有限步 CGL 与 softmax 注意力的定量偏差。
- **平台限制**：已降级为次要问题（RTX 5070 12GB 解释不了 Adding 50% 随机和 CIFAR 35%；欢迎有 A100/H100/TPU 的人复核，但不再是最高优先级）。

## 社区实验与 PR 政策

- `experiments/<作者或主题>/` 为隔离的社区实验区，不改动原 `src/`。
- PR #1（`experiments/order_field/`）按社区实验接受；评审回复见 `docs/pr1_review_response.md`。
- 提交前请先对照上面的新规则检查；不满足对照要求的提交会先要补实验。

## 引用

```bibtex
@misc{hormonicformer2026,
  title={HormonicFormer: A Field-Theoretic Framework for Neural Sequence Modeling (Abandoned)},
  author={sdk123132},
  year={2026},
  note={Unpublished. Theoretical results are archived; empirical claims are not reproducible from the main tree. See experiments/rescue/REPORT.md for matched-control results.},
  howpublished={\url{https://github.com/sdk123132/HormonicFormer}}
}
```

## License

MIT — see [LICENSE](LICENSE). Use freely, but manage your expectations.

---

*"Not all who wander are lost, but this one definitely got lost." — The Author, after seeing PPL 805*

## 修订记录

- **2026-12-24**：重写 README（真实状态、可复现性边界、社区实验结论、新挑战规则）；新增 `LICENSE`、`requirements.txt`、`experiments/rescue/`、`docs/pr1_review_response.md`。
- **2026-09-30**：目录校订——旧版 `Project Structure` 与实际磁盘不符；实际文档在 `docs/`，代码在 `src/v1/hormonic_v6_fix/` 与 `src/v2/`，第一代产物在 `archive/第一代/`，根目录没有 `论文草稿/` 与 `第一版/`。
