# 33 · W6 修订复审（对 notes/29_review_w6.md 的逐条回执）

- 复核：V6（只读复审）；唯一写入：本文件。未改 25 / JSON / 其他文件；未联网、未 git、未写 13/14。
- 对象：notes/25_g4_c1c3_stats.md（338 行 / 47,221 字节）与 results/25_g4_c1c3_stats.json（87,496 字节；schema 仍为 g4_c1c3_stats_v1，新增顶层 revision_v6）。
- 方式：Python 3.13 纯 stdlib 精确重算（整数/Fraction）+ JSON 逐字段核对 + 修订前错串全文残句扫描 + 对 13 的 1632 / 16 冻结 JSON 只读重放。
- 结论：**M2-1 … M2-12 全部落实**；抽查 4 个关键数字与 JSON 一致；未发现修订引入的新矛盾。剩余 4 个轻微表述项（R-1…R-4）+ 3 条观察/提示，均不阻断。
- 判词：**PASS**。

## 1 逐条核对（M2-1 … M2-12）

| 项 | 修订落点（新版行号） | 落实 | 复核证据 |
|---|---|---|---|
| M2-1 | §2.2 表新增 @0.91 列；L173 反解；L221 §2.5；JSON threshold_table 增 0.91 键 | 是 | p*=0.90737322；@0.91 功效 0.80883435；0.84→0.56515703、0.80→0.43620762。@0.91 列 14 行逐行复算一致：0.8088/0.9134/0.9601/0.9962/0.9982/0.9992/0.9996/1.0000×7。JSON N=9 的 0.91 frac 202208586874515403/250000000000000000 == 精确值。旧串 0.83/0.84 仅余于修订说明中的对照（p=0.84→0.5652），无错解残留。 |
| M2-2 | L11、L123（§1.6 第 3 条）、L302（§5）、JSON verdict.frozen_design_16 与 point_estimate_caveat | 是 | 只读重放 16 cf：icam2_g0076 design_rule [+,280,10]，F2 BA=2706/5239，new=171/338（cmp_new=W，ng_above_win_new=true），old=108/199（L），n_pos=31，benign=True；b2camp200 [-,10,20]、BA=1/2、cmp_new=T；1632 冻结 icam2_g0076 的 M_learn=M_new=[20,10,+]。旧串 (=M_new, tie) 在 JSON 0 次命中。 |
| M2-3 | L263（§4.1 第 6 条）、L275（判词表）、JSON futility F1 与 verdict 行 | 是 | JSON 全文：无旧断言；唯一 all admissible 命中为禁令句 Do NOT take max over all admissible rules: mu=0 gives n_pos=200,n_neg=0。F1 改为 max_{r: held_benign(r;h)=True} n₊(r,h)。措辞见 R-1。 |
| M2-4 | L11、L57（Corollary W6-2s）、L121（主证 1）、L122（余量+条件）、L238（§3.1）、L259（§4.1 第 2 条）、§4.1 第 5 条口径注、§6.7、JSON primary_proof / current_convention_margin / guard_rules 第 4 条 | 是 | 主证=(A9)+n=200<316（η=1/10 单 316、联合 892）；n₊≤31 降为现行口径（规则决定阈值、10 步网格、n=200）余量并写明条件；固定留出标签须重报 n₊ 表的注已入笔记两处与 JSON；Corollary 用 Y→1−Y 对称，成立。 |
| M2-5 | §2.3 第 1 条；JSON literal N_min[4/5]=1 与 N_min_note | 是 | N=1,k=1：size=1/2、power=0.8 恰等号；严格 >0.8 → N=4,k=3,size=5/16,power=0.8192。 |
| M2-6 | L115（§1.5 关键事实）；JSON n_pos_small_count_qualification | 是 | 随机化功效 (1/20)/(1/16)·(3/5)⁴=324/3125=0.10368 复算一致；非随机化 + 最不利对（差异仅在 TPR）限定已入文与 JSON。 |
| M2-7 | L224（§2.5 注）、L287（§4.2 第 6 条） | 是（附注见 R-3） | PASS 判词改为 S≥k(N_pre)（N=9 即 S≥8）；S≥8 ⇒ 行计数为 (3,3,2) 排列或 (3,3,3) 正确；guard 为空条件的说明在 N=9 正确。 |
| M2-8 | L115 末、L121–122、§3.1（L238 段）、§1.6 第 2 条；JSON mde_table_note | 是 | N(7/60;1/20,4/5)=115（c=67，size 0.04640796，power 0.80208218；N=114 power 0.76891437 不可行）✓；F1/F3 n₋=45/44<115 ✓；7/60 仅在“不施加 (A9)”成立已写明。 |
| M2-9 | L278（CERTIFIED_WIN 的精确单侧检验）；JSON certified_win_test | 是 | 定义含正类不协调计数 D、E、m=D+E、tie 丢弃、H0 下 D~Bin(m,1/2)、单侧尾、α′=α/6=1/120、m=0 或 c>m 不拒绝、或 §2.4 置换备选 + 须 (A9) 地板。判词表 CERTIFIED_WIN 行同步加 and floors met。 |
| M2-10 | L65（§1.2 第 1 步）、§6.7；JSON monotonicity_note | 是 | 删“当且仅当 n<N”；改按 N 的最小可行定义，只声明 n=N 可行 / n=N−1 不可行，并注明不假定单调性。本复核发现 N=116 略回落（R-5），佐证该写法必要。 |
| M2-11 | L263 起（F1–F5 纯条件式）+“当前夹具状态注”；JSON current_state_note | 是 | “立即触发”已删；状态注移入独立字段（part4…criterion3_prereg_minimal_spec.current_state_note）。 |
| M2-12 | JSON source / verdict.frozen_design_1640；L11、L123、§5 | 是 | source 改为 readings.design_panel.[fam].runs/variants.held_quadrants（1632 无顶层键）；1640 写“同时胜两臂 0/12（仅 vs new 2/12：ly、icam2_ly；仅 vs old 0/12）”与 config_summary qual_new=[ly,icam2_ly] 一致。 |

## 2 独立抽查数字（4 项 + JSON 一致性）

1. **p* 与 @0.91**：解 9p⁸(1−p)+p⁹=0.8 得 p*=0.90737322（二分 80 步）；p=0.91→0.80883435、0.84→0.56515703、0.80→0.43620762。与 L173/L221/L321 与 JSON validation（n9_power08_root_approx=0.90737322 等）一致。
2. **n₊=4 随机化功效**：UMP 随机化水平-1/20 检验在 X=4 以 0.8 概率拒绝，功效 = 0.8·(3/5)⁴ = 324/3125 = 0.10368，与 L115 一致。
3. **N(7/60;1/20,4/5)=115**：c=67，size 0.04640796，power 0.80208218；N=114（c=67）power 0.76891437 不可行。与 §1.5/§6.7/JSON mde_table_note 一致。
4. **icam2_g0076 反事实**：16 JSON：design_rule [+,280,10]、F2 BA=2706/5239、new_BA=171/338、old_BA=108/199、cmp_new=W、cmp_old=L、ng_above_win_new=true、n_pos=31、held_benign=True；b2camp200 [-,10,20]、F2 BA=1/2、cmp_new=T、n_pos=15、benign=False。与 L123/L302 与 JSON verdict 一致。

JSON 一致性/完整性：json.load 通过；字节 87,496（与 L2 声称一致）；笔记 338 行 / 47,221 字节；revision_v6.fixes 覆盖 M2-1…M2-12；validation 增 n9_power08_root_approx / n9_power_at_0_91 / n9_power_at_0_84 / N_7_60_single / randomized_power_n4_eta_1_10 / literal_Nmin_p1_0.8 / n200_lt_2x158_316 / icam2_g0076_cf_rule / icam2_g0076_cf_F2；顶层无 any_retrained_rule（已拆为 primary_proof + current_convention_margin，见 R-6）。

## 3 剩余问题（全部轻微，不阻断）

- **R-1（轻微，逻辑措辞）**：F1 futility 的“（等价：不存在规则 r 使 held_benign(r;h)=True 且 n₊≥N_floor 且 n₋≥N_floor）”并非严格等价：max_{held_benign} n₊ < N_floor ⇒ 该句成立，但反之不然（可取 n=400、N=158，有 n₊=300、n₋=100 的规则：max n₊≥158 而“成对地板可达”为假）。位置 L263、L275 与 JSON futility F1/verdict 行。修法：把“等价”改为“（更强的成对地板写法：不存在 r 使 …）”，或拆为 F1a/F1b。当前 n=200<316 下两者皆真，对现行判词零影响。
- **R-2（轻微，措辞）**：L65 “n < N(η;α,β) 时不存在可行的水平-α 检验”应写“不存在同时满足 size≤α 与 power≥1−β 的检验”（平凡水平-α 检验恒存在）。建议加“(即同时满足两约束)”。
- **R-3（轻微，注）**：L224 / L287 的“仅 N≥12 才有区分力”在“每行 3 留出”的面板下不准确：R 行（N=3R）、k(3R) 时，无法触发 two_rows3 的行和上限为 3+2(R−1)=2R+1；R=4（N=12,k=10>9）、R=5（N=15,k=12>11）仍为空条件，首个可能触发的是 N=18（R=6,k=13=3+2×5，如行计数 (3,2,2,2,2,2)）。修法：改为“仅 N≥18（≥6×3 面板）才有区分力”。
- **R-4（轻微，公式）**：L259 “按先验 ⌈N_floor/π⌉”在 (A9) 下应为 max(⌈N_floor/π⌉, ⌈N_floor/(1−π)⌉)（π=正类先验；两类都要 ≥N_floor）。
- **R-5（观察，支持修订）**：N(7/60) 的可行集在 n 上非上闭：N=115 可行（power 0.80208），N=116 因 UMP 阈值 c 由 67 跳到 68 反降为 0.78026<0.8；N=158 的 0.1 处亦然（其 n* 附近已核）。修订后“按最小可行 n 定义、不假定单调性”正确；对外引用时不要写“n≥N 即保证 power≥1−β”，应写“n<N 必不可行、n=N 可行”。
- **R-6（提示）**：JSON verdict 字段改名（移除 any_retrained_rule，新增 primary_proof / current_convention_margin）；下游若按旧键索引会 KeyError，读取器需同步。
- **R-7（提示）**：§1.5 MDE 表 n=4 行仍写“无（最小 size 2⁻⁴=1/16>1/20）”，属非随机化口径（表下“关键事实”已限定）；可在该格加“（非随机化）”。

## 4 对外可引用 2 条（修订后）

1. **[Theorem W6-2] + [Corollary W6-2s] + §1.3 / §1.4 表**：认证 BA 差 >η 须 n₊≥N(η) 且 n₋≥N(η)，总样本 n≥2N(η)；η=1/10 时 N=158（单比较，n≥316）、N=446（3 留出×2 臂 6 比较合取，n≥892）。当前三留出族 n=200<316 ⇒ 判据 3 的“3/3 严格（可认证）胜两臂”在现行 n=200 夹具上对任何 η≤1/10、任何规则/标注、任何阈值口径都不可能（主证与口径无关；F2 的 n₊≤31 只作现行口径余量）。
2. **[Proposition W6-3] + §2.1 / §2.2 表**：N=9 对时 P(S≥6)=65/256（“6/9”不显著且不满足字面 >2/3）、α=1/20 最小显著 8/9=5/256、p₁=2/3 功效仅 0.1431；N=9 要 0.8 功效须 p₁≈0.9074（0.91→0.8088；0.80 只有 0.4362），而 p₁=2/3 需 N_min=58 对（k(58)=36，power 0.8120）。

## 5 判词与边界

**PASS**。M2-1…M2-12 全部落实，抽查数字与 JSON 一致，无新矛盾；R-1…R-7 均为轻微表述/提示，无阻断项。

边界：未重跑 13/14 自动化脚本；未复核本轮未触及的 §1.1 格距表、§1.4 S2/S3、§2.4 置换/分层/Wilcoxon 数值（首轮 29 号已逐项精确复现，本轮修订未改动这些表）；只读复核限于 25 与 25 JSON、1632/16 的既有冻结字段。
