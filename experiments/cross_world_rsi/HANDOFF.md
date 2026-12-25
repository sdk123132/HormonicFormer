# HANDOFF — 跨世界 / 谱系 RSI 数学研究（交棒文档）

> 更新时间：2026-12-25 11:05（给接手的 AI）
> 工作目录：`C:\Users\MR\Desktop\论文\04_流形神经\experiments\cross_world_rsi\`
> 本文件是**唯一入口**：先读本文件 → 再读 `BRIEF.md`（符号与所有权约定）→ 再按需要读 `notes/` 与 `results/`。

## 0. 这件事的目的（为什么做）

用户的项目群：`04_流形神经`（HormonicFormer，类生物/CGL 场框架）、`13_因果自迭代AGI`（自修改与有效 RSI 的形式化与 G4 门）、
`14_条件承接RSI`（跨世界遗产承接）、`01_新框架`（Bregman 注意力）、`02/03`（异方差 ILP / PALR）。
用户的目标：**把“类生物框架 + 自驱动 RSI”做成有数学基础的、可踹开 13 号项目 G4 门的方向**；他明确要“数学上做出点东西”，
允许并行研究与长时间投入，并要求诚实（负结果也算成果，不许粉饰）。

本轮（00:30–03:40）产出：**7 组可引用的数学结果**（零迁移、机制非不变负界、制度不变推论、PAC-Bayes 证书界、真实 Δ>0 正迁移、
谱系复合、14 条件承接条件定理）、**G4 判据 4 的联合精确界与新预注册草案**、**判据 3 的 BA 全重扫**、**预注册/挑种子审计定理**，
以及 **Bregman 注意力失效理论**、**σ²/PALR 理论（含对 03 的一处重要实证纠正）**。

## 1. 硬约束（务必遵守）

1. **只在 `04_流形神经` 目录内写文件**；`13_`、`14_`、`01/02/03` 全部**只读**。
2. **绝不写 13 的 docs/results/src/logs、不碰 `round.lock`/`STOP`/编号领号/其自动化脚本、不 git push**。
   13 号项目的自动化流程**同时在跑**（已推进到 docs 1640–1643），我们必须错开；引用 13 时只读其最新 docs。
3. 算力：本机 RTX 5070 Laptop（8 GB）；**限制 2 个 CPU 线程**、不跑重训练；纯 stdlib/Fraction 精确计算优先。
4. 不联网、不编造文献引用（可引 13/14 内部文档编号与内部结果）；不确定的一律标 `[Conjecture]`/`[Interpretation]`/`[Heuristic]`。
5. 结论分档词固定：`[Theorem]` `[Lemma]` `[Corollary]` `[Proposition]` `[Conjecture]` `[Counterexample]` `[Interpretation]`；
   验收判词固定：**PASS / PASS_WITH_FIXES / MAJOR_ISSUE**；实证对应关系必须标“**实例 / 条件性实例 / 方向一致**”三档（见 `notes/01` §0.4）。

## 2. 文件地图与验收状态

### 2.1 理论主线（notes 01–03、09、11、26、27）
| 文件 | 内容 | 验收 |
|---|---|---|
| `notes/01_definitions_zero_transfer.md` (43.7 KB) | 形式化 + **Theorem 1 零迁移**（ε=0 ⇒ sup_ρ G=0；固定源 minimax 精确等式）+ **Theorem 2 机制非不变负界**（精确恒等式、2γ_mθ 下界、2L·TV 上界、无边际反例）+ **Prop 3/3′ 制度不变推论** | V1 PASS_WITH_FIXES（06/10），V1.1 已修 |
| `notes/02_positive_transfer_bounds.md` (41.3 KB) | 搬运风险界 `min{TV,√(KL/2),1−ε_B}`、继承先验 PAC-Bayes 证书/样本复杂度、阈值退化、覆盖缺口 κ_cov | V1 MAJOR→修订→PASS_WITH_FIXES（08），小修完成 |
| `notes/03_lineage_rsi_and_overfit_prior.md` (49.0 KB) | 谱系 RSI：过拟合→先验 PAC-Bayes（Thm1）、带 sound 闸门跨代复合（Thm2）、两个精确负迁移反例、归零/饱和、**Conjecture 判据 P1–P6** | V1 PASS_WITH_FIXES（13）→修订→PASS_WITH_FIXES（23） |
| `notes/09_positive_actual_delta.md` (51.5 KB) + `src/positive_delta_check.py` + `tests/test_positive_delta_check.py` | **真实 Δ>0**：带噪指认模型闭式、阈值 p≥γ、p=1/N 零、1/N<p<γ 时 Δ 只来自平局、Prop 09-3 无对齐不可行 | V2 PASS（23） |
| `notes/11_conditional_receiver_theory.md` (62.6 KB) | 14 的 {select,abstain,probe} 形式化、**Theorem 3 条件零迁移 (Z1)+(Z0′)**、ZERO_EQ 33/33、P11-COMPOSE | V1 PASS（14/17） |
| `notes/26_regime_conflict_theorem.md` (53.4 KB) | **Theorem A 无冲突零收益**、**Theorem B 一般上界/对齐分解**、**Theorem C 二次 K=2 闭式 + 相位过渡**、Prop C3 收缩闭式 | V1 MAJOR→修订→PASS_WITH_FIXES（28/31） |
| `notes/27_positive_delta_extensions.md` (65.0 KB) | 任意先验（N=2 闭式、**反例 p=5/12>γ 却 Δ=−6/25**）、比值序单调（Thm 27-4）、有限源样本 m≥2ln(1/β)/Δ²、n 窗口与速率 I₀、多好集阈值、**证书-真实阈值差 ln(Nγ) nats** | V7 PASS（30/39） |

### 2.2 G4 踹门（04、15、16、24、25、32）
| 文件 | 内容 | 验收 |
|---|---|---|
| `notes/04_g4_math_attack.md` + `results/04_*.json` | 判据 4 **联合超几何单侧界**：n=200、α=1/20 ⇒ L=49/853 > 43/853 > δ=1/20（X₊=17,X₋=0）；iid 46/853；前缀扫描 n=195；判据 3 指标退化恒等式 U=p·TPR+(1−p)·TNR；判据 2 盘上 L3=0 | V1 PASS_WITH_FIXES（12） |
| `notes/15_g4_c4_pathA_prereg.md` + `results/15_*.json` | **路径 A 预注册草案**：SHA-256-CTR SRSWOR 采样器、黄金向量、联合上下界、功效（n=200 单次 14.94%）、判词树/四栏/缺口清单 | V4 PASS（19/22） |
| `notes/16_g4_c3_ba_full_rescan.md` + `results/16_*.json` | **判据 3 BA 全重扫**（144 格/432 臂值）：BA 下 3/3 严格胜=0；反事实 design-BA-ERM 在 icam2_u0126 有 2/3 NG-above 近失，瓶颈在 F2 留出正类 0/1 | V3 PASS（18/20） |
| `notes/24_g4_c4_fullstat_bound.md` + `results/24_*.json` | **完整 (X₊,X₋) 精确界**：C1=rect c₂=1 在 n=200 下 (17,0)/(17,1)/(18,1)/(16,1) ⇒ L=46/46/50/43（X₋=1 也可认证）；功效 C1 0.19380 > C2 0.17664 > C0 0.14943 > 边际 0.05682；n=600 单次 C1 0.75084/C2 0.77552 > 1641 的 0.67767；80% 最小 n=594(C1)/655(C2) | V10 PASS_WITH_FIXES（37，仅措辞/口径 F1） |
| `notes/25_g4_c1c3_stats.md` + `results/25_*.json` | 判据 3/1 统计理论：**W6-2 认证须 n₊,n₋≥N(η) ⇒ n≥2N**（η=1/10 ⇒ 316/892）；**W6-3**：N=9 时 6/9 胜不显著（65/256）、最小显著 8/9（5/256）、p₁=2/3 功效 0.1431、N_min 158/58/37/23/18；F2 结构性不可达；W6-C1/C3 预注册规格 | V6 PASS（29/33） |
| `notes/32_prereg_grinding_audit.md` + `results/32_*.json` | **预注册/挑种子审计**：G 次只报通过 ⇒ FWER ≤ min(1,Gα)（独立时 1−(1−α)^G 紧）；信标熵按攻击者预算 B_max 定 k（线性 ⌈log₂(B_maxα/ε)⌉、生日 ⌈log₂(B_max²α/ε)⌉）；48 选报 size 0.914742；事后改 δ 的伪造反例；哈希链审计定理；13/14 硬规则与 13 项清单 | V8 PASS（35/38） |

### 2.3 机检（05 + scripts/tests）
`src/lineage_check.py`（94/94 checks）、`src/positive_delta_check.py`（368 点闭式/460 点恒等式/27·256·19683 枚举）、
`src/bregman_check.py`（29/29）；对应 `tests/test_lineage_check.py`（54 passed）、`tests/test_positive_delta_check.py`（17）、
`tests/test_bregman_check.py`（10）。全目录 `pytest -q` = **81 passed**（汇总 02:05 亲跑）。
笔记 `notes/05_machine_checks.md`（V2 PASS，21）。其余机检在各笔记内嵌（部分未落盘脚本，已标注）。

### 2.4 其他项目（34、40）
- `notes/34_bregman_attention_theory.md`（项目 01）：ψ 二次 ⇒ 与点积注意力**精确等价**；ψ₀ 的 Bregman 注意力≠点积注意力（等价条件：该行可见 key 的 ‖k_j‖² 为常数）；α 消融因果隔离出 key 范数惩罚（PPL 45.1→656.6）；F1 锚定 `s^{F1}=−[D(k‖q)−D(k‖0)]/T`；**发现 01 的 attention.py(6/30 18:42，单头 768 维) 晚于 BLOCKED_G2.md(18:26)，64 维 ψ checkpoint 不可加载** → 重跑前必须定架构。V9 PASS_WITH_FIXES（36/41）。
- `notes/40_sigma2_palr_theory.md`（项目 02/03）：非凸界与最优分配 **η_l ∝ 1/σ_l²**（反单调），PALR 的“σ² 大 ⇒ lr 大”只有在 σ̂² 代理梯度信号时才对（ILP σ̂² 是预测残差，与梯度噪声不可识别）；**关键实证纠正：03 的 PALR 运行 warmup=1000=T=1000 且 apply_palr 要求 step>warmup ⇒ 调制从未触发**，23.06/23.23 vs 23.28/23.31 只能解释为 warmup 日程。**待验收（V11 中断）**。

## 3. 未完成 / 待办（接手后按此顺序）

**P0（立刻可做，≤1 小时）**
1. **刷新 `SUMMARY.md`**（现停在 02:06，只覆盖到第四轮之前）。把 §2.2/§2.3 的 24、25、26、27、32、34、40 与最新判词补进去；
   并把 W9 的更正写进去：**15/19/22 里 R=8/R=12 的 any-pass 数字不能当“族级证书”**（size 会被低估），路径 A 的 R 合并必须用 α/R 并界或分层确认性检验。
2. **补 W11（项目 02/03）的独立验收** → 新文件 `notes/43_review_w11.md`（V11 中断）。重点：核对 03 的 PALR “调制从未触发” 是否真有代码/日志证据、02 四模式排序与 13.8×/1.70×/1.66× 等数字、toy 精确值（界不保序 0.5095 vs 0.06284、c=1/2 发散 E₂≈10^35.2）。
3. **补 W5 的 F1/F3 措辞修正**（V10 判词 PASS_WITH_FIXES，问题在“覆盖口径”与对外比较措辞，见 `notes/37`）。

**P1（用户明确要求过）**
4. **重做 W12：信任根/自修改安全与不可能性定理**（上次研究中止，未产出）。
   用户提示：**“使用积分就行”** —— 即优先用**积分/测度（计数测度、Tonelli/交换积分、或对接受域求测度）**的方式做自证不可能与
   风险界，而不是纠缠对角化构造。目标文件：`notes/42_trustroot_selfmod_theorem.md` + `results/42_*.json`。
   必含：Theorem A 自证不可能（信任根不可自改）；Theorem B 固定信任根下 B 次尝试风险 ≤ B·α_v（并给“允许改 V 则失效”反例）；
   Theorem C 终止性（严格下降秩函数 ⇒ 有限终止；去掉条件可循环）；Proposition D 回滚/审计单步安全；1 个有理数 worked example。

**P2（可选扩展）**
5. 未触及的项目：**06_宏建模底层**（PAC-Bayes 扩散界、arXiv/chinaxiv 包）、**08_项目8**（Waterline 凸对偶定价、S4/LayerScale 协议、负面结果章节）、
   **10_CLSC_compression**（跨层共享谱子空间压缩）、**09/12**（grokking/clocklaw 尖锐度律）。
6. 与 13 的衔接只读完成、**未写入 13**；若要交接给 13 号项目组，需由用户决定是否把这些文档作为编号单元提交（13 有领号与双审机制）。

## 3.5 第六轮已完成（2026-12-25 下午，W13：数学基础补全）

用户指令「把数学基础补全」→ 三个此前明说未证的缺口已填：

- **`notes/44_social_aggregation_theory.md`**：社会 = 乘积池化（Def 44-1）；**Theorem 44-1 池化阈值定理**（`∀j Π_k A_j^{(k)} ≥ r^K ⇒ Δ_pool>0`）；**Counterexample 44-1**（两专家各 −1/2 → 池化 +1/2；线性混合 −1/2）；Prop 44-2/44-3/44-4/44-5。
- **`notes/45_finite_sample_infinite_class.md`**：Thm 45-1（有限 m 精确界 + 乘积耦合 `1−(1−ε)^m`；表 45-1：m=10→2.5887 … m=5000→2.9948，极限 ln20=2.995732）；Prop 45-1（统计零≠结构零，mε≥1 即空界）；Lemma 45-2a（01 证明不需有限性）；Cor 45-2（`S_r` 凸几何、唯一取等 π^γ）；Lemma 45-3（α/G 摊薄，G=8 精确 0.0489198156，α′=0.0063912）；Prop 45-4（同时性样本成本 G=1→600 … G=32→41376）。
- **`notes/46_axiom_dependency_map.md`**：A1–A10 × 24 条定理依赖矩阵 + 逐行反例锚点；诚实列出 A2/A3/A6/A8 为结构性反例（无单一有理数）。
- **`src/foundation_check.py`**（A–I 组，**52/52 passed**）→ `results/44_foundation_checks.json`（10196 bytes）；**`tests/test_foundation_check.py`**（**13 passed**）。
- 全目录 `pytest -q` = **111 passed**。

**复现**：
```powershell
cd "C:\Users\MR\Desktop\论文\04_流形神经\experiments\cross_world_rsi"
& "C:\Users\MR\anaconda3\python.exe" src\foundation_check.py     # 52/52
& "C:\Users\MR\anaconda3\python.exe" -m pytest -q                # 111 passed
```

**仍在的开放项**（44/45 文末各自列出）：无限类「阈值定理」未证；投票型聚合/最优社会规模 K/代理相关性未做；α 的最优分配未做；ε 的可观测反演界未做。

## 4. 工作方法（照做即可）

1. `BRIEF.md` 定义共享符号（世界/经验包 E/承接器 ρ/预算 n/增益 Δ/T1–T3/谱系 γ_g）、经验锚点（13 的 1055/1058/1061/0956/1136/1418/1633/1634/1635/1639，14 的 C0–C8）、
   **文件所有权表**（每个撰写组只写自己名下文件）。
2. 流程模板：**理论组 → 独立复核 → 打回原作者修 → 快速复审 → 判词闭环**。本轮共 16+ 名研究者、
   41 篇笔记、21 篇审稿/复审报告；每篇结论都有独立复算（复核者必须自己重算，不得复述作者结论）。
3. 流程约定：投稿笔记写完由独立审稿人只读复核，意见逐条落回原作者修订（避免重复劳动）。
   同一时间最多 4 条线并行。
4. 数值纪律：一律 Fraction/整数精确；JSON 落盘并与笔记一致；不可复跑的要显式标注“可复核性缺口”。
5. 结论纪律：不得把 13 的既有判词改写为 MET；自产结果只能写 `*_SCOPED`；跨项目对应关系必须标三档。

## 5. 复现命令

```powershell
cd "C:\Users\MR\Desktop\论文\04_流形神经\experiments\cross_world_rsi"
& "C:\Users\MR\anaconda3\python.exe" src\lineage_check.py        # 94/94
& "C:\Users\MR\anaconda3\python.exe" src\positive_delta_check.py # 09 机检
& "C:\Users\MR\anaconda3\python.exe" src\bregman_check.py      # 29/29
& "C:\Users\MR\anaconda3\python.exe" -m pytest -q               # 81 passed
```

## 6. 已知坑与注意事项

- **13 在动**：外部自动化流程持续推进（docs 已到 1640–1643：1640 判据 3 换指标、1641 判据 4 边际 CP n=600 预注册、
  1642 无条件界 D(200)=7223/34120=4.23δ、1643 判据 1/5 预注册）。引用 13 数字前**务必重读最新 docs**，避免引用过期结论。
- **别再建议 1641 已被我们超越**：我们的 C1/C2 在 n=600 的单次功效 0.7508/0.7755 优于 1641 的 0.6777，但这是**不同检验族**，
  需 13 自己决定是否新预注册；我们只提供方案与功效表。
- **any-pass ≠ 族级保证**（见 W9）：任何 R 次重复的合并规则要写清 α/R 并界还是分层；否则会低估 size。
- **13 的 1642 无条件界与我们的 SRSWOR 界不冲突**：无条件（对任意子集）需 n≥810/842；设计型（SRSWOR 随机化）才能用联合界，
  且必须冻结种子/索引并外部见证，否则存在挑种子攻击（见 32）。
- **04 的旧架构线（局部/空洞 CGL 混合器）与 rsi_probe 的标量超参线已关闭**（见 `experiments/rescue/REPORT.md`、`experiments/rsi_probe/README.md`），
  不要重复投入。
- **01 项目实现时间线不一致**（见 34）：重跑 Bregman 前先确认用哪版 attention.py（单头 768 vs 多头 64）。
- **03 的 PALR 证据无效**（见 40）：若要重做，必须修 warmup 并加“同均 lr 对照”。
