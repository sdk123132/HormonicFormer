# BRIEF — Cross-World / Lineage RSI 数学研究（2026-12-25）

## 0. 任务与边界

- 目标：为“跨世界/群体（谱系）RSI”建立可证伪的数学基础，并尽量给出能“踹门”的结果：
  - 形式化世界、经验/继承包、承接器、跨世界增益、谱系 RSI、带验证的继承；
  - 零迁移（不可能性）命题 + 正迁移界 + 谱系复合条件；
  - 结合 13/14 的既有读数（C50–C52、D3B、TransportSpec、G4 五判据、14 的 C0–C8）给出可检验的判据与“踹门”建议。
- **只允许写本目录**：`04_流形神经/experiments/cross_world_rsi/`（各组只写自己名下文件，不改别人文件）。
- **13 / 14 目录只读**：不写、不改、不运行其自动化脚本、不碰其 round.lock / STOP / 编号。
- 不开网络、不做 git 操作、不跑 GPU；Python 用 `C:\Users\MR\anaconda3\python.exe`；机检脚本只用 stdlib、确定性（无 random/time/datetime）、精确 Fraction。
- 每个交付物：3–6 页 markdown；命题编号；每条明确标 [Theorem] / [Proposition] / [Conjecture] / [Empirical fit]；写清假设与局限；禁止编造引用（可以不引文献，或只引 13/14 文档编号与内部结果）。

## 1. 共享符号（所有笔记必须沿用）

- 世界 `w ∈ 𝒲`：一个任务分布 `P_w` 定义在 `𝒵 = 𝒳 × 𝒴`（或一个有限决策/SCM 问题），风险 `R_w(h) = E_{P_w}[ℓ(h(X),Y)]`。可选有限假设类 `ℋ`（小合成世界里有限，便于精确机检）。
- 源经验（遗产/继承包）`E ∈ 𝔈`：由源世界集合 `S` 的数据与经验规则生成（可含候选规则、先验、失败记录、来源谱系）。
- 承接器 `ρ ∈ ℛ`：映射 `(E, D_t) → h`（可用目标世界的公开观测 `D_t`，样本数 ≤ n；不得看目标真值之外的信息如评价器内部状态）。
- 跨世界迁移增益（正 = 帮助）：
  `Δ_{S→t}(ρ, E, n) := E[R_t(h_0(D_t))] − E[R_t(ρ(E, D_t))]`，`h_0` 为同等预算、无遗产的基线承接器。
- 可迁移性三条件（沿用 13 的 1136/1418）：
  - **T1 机制不变性**：源/目标的 `P(Y|X)` 或机制族一致（或风险泛函在搬运映射下不变）；
  - **T2 支持重叠**：目标关键事件的分布在源下有正下界支持（ε-overlap / density-ratio bound / TV 有界）；
  - **T3 可识别性**：从可观测数据能把“该搬什么”识别出来（否则只能给界或判 UNTESTABLE）。
- 谱系：世界序列 `w_1,…,w_G`；第 g 代经验 `E_g` 只来自 `w_{≤g}`（可包含前代“过拟合残差”＝样本特异的偏好/先验）；承接器 `ρ_g` 产生第 g 代结论；跨代增益 `γ_g`；验证闸门（声学/统计检验、δ 边际、错误率 α）。
- 制度冲突判据（来自 04 的 probe 1–5 负结果）：若存在公共最优常参 `θ*` 使各 regime 无冲突，则自适应/自驱动可塑性无正收益；只有 regime 最优参数分离（oracle gap > 0）且内部信号可在动作前检出（延迟 d），自适应才可能有正收益。

## 2. 必须对齐的经验锚点（只读）

- 04 负结果：`04_流形神经/experiments/rescue/REPORT.md`；`04_流形神经/experiments/rsi_probe/README.md`（probe 1–5：惊讶→lr/遗忘门 被恒定 lr=2e-3 全面击败；信号能检测切换但无独立增益）。
- 13 文档（`C:\Users\MR\Desktop\论文\13_因果自迭代AGI\docs\`）：
  - `1055_结果_C50跨世界经验迁移_P4_CROSS_WORLD_TRANSFER_SCOPED_2026-12-16.md`：Δ_cross 均值 446,808.85，95% t 下界 254,393.43，11/12 正；Δ_sameB 均值 578,445.28。
  - `1058_结果_C51跨世界P1_P1XW_NO_HOLDOUT_GAIN_2026-12-16.md`：世界 B 主判据均值 −50,443.00 ≤0，6/12 正；配对世界 A 均值 +915,474.89，12/12 正。
  - `1061_结果_C52跨世界P1世界变体系列_W5_P1XW5_DIRECTION_ONLY_2026-12-16.md`：世界 B′=W5 均值 +210,535.38，95% 下界 −45,255.07（8/12 正），方向仅。
  - `0956_结果与判词_D3b跨世界为零_2026-12-06.md`：跨世界效应 D=1/80=0.0125，95% CI [−0.0292,0.0542] 含 0，判 `D3B_跨世界为零_格级`；目标真骨架 (3,2,0) 在源出题器下采样概率 0.1/22≈0.0045；不是负迁移、是“归零”。
  - `1136_标注_D3B跨世界迁移transportability事后标注_2026-12-19.md`：T1 机制不变性不满足、T2 支持集重叠不满足；Bareinboim–Pearl transportability 语言。
  - `1418_理论_因果迁移内化_TransportSpec与U_migrate_4世界机检_2026-12-22.md`：TransportSpec + U_migrate，三条件逐条 SATISFIED/VIOLATED/UNTESTABLE，三值分支 STRUCTURAL_ZERO_TRANSPORT / TRANSPORT_BOUND_OR_MEASURED。
  - `1634_理论_判据2口径与判据5分账唯一化_2026-12-24.md`、`1635_理论_G4五条判据再判定v3_2026-12-24.md`、`1639_收口_第十三波_问题清单与下一步_2026-12-24.md`：G4 五条判据 5/5 DEVICE_READY_SCOPED、0 MET；判据 2 字面不可达（L3=0）；判据 3 胜出全退化臂（raw 3/12、min 0/12、非退化 0/12）；判据 4 区间 [39/853, 102/853] 含 δ=1/20，前提 C 字面被拒，需 n≥243/324；判据 5 唯一分账 OPEN；下一步 N1–N5。
  - `00_CHARTER.md`（G4/L4 定义）、`00_CHARTER_B.md`（G5a 跨代复合 / G5b 开放域描述长度）、`02_ROADMAP.md`（G3.5 经验迁移门、G4 五判据原文）。
- 14 文档（`C:\Users\MR\Desktop\论文\14_条件承接RSI\`）：`00_CHARTER.md`（继承包/条件承接器/负迁移抑制/正迁移/跨代承接增益定义、C0–C5）；`PROGRESS.md`（C0–C8 族内 scoped PASS，族外 C6/C7/C8 增益全 0 = BOUNDED）。

## 3. 分工与文件所有权（严禁越界写）

| 研究组 | 名下文件 |
|---|---|
| A 理论（零迁移/定义） | `notes/01_definitions_zero_transfer.md` |
| B 理论（正迁移界） | `notes/02_positive_transfer_bounds.md` |
| C 理论（谱系 RSI/过拟合→先验） | `notes/03_lineage_rsi_and_overfit_prior.md` |
| D G4 踹门math | `notes/04_g4_math_attack.md` |
| E 机检 | `src/lineage_check.py`, `tests/test_lineage_check.py`, `results/lineage_check.json`, `notes/05_machine_checks.md` |
| 汇总 | `BRIEF.md`, `README.md`, `SUMMARY.md` |

## 4. 交付标准

1. 每份笔记开头一段“核心结论（3–5 行）”，标明解决了什么、还缺什么。
2. 定理/命题必须写清假设、结论、证明（可紧凑）、反例或边界；不要用“显然”跳过关键步骤。
3. 与经验锚点显式对应：哪个数字/判词是你的命题的实例、哪个不支持。
4. 机检：纯 stdlib、确定性、精确 Fraction；`python -m pytest -q` 通过；结果 JSON 落盘；不依赖网络/时间/随机。
5. 完成后回报：文件路径 + 5 行内摘要 + 已运行命令/检查结果。
