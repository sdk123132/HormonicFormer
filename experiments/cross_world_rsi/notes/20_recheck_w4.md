# 20 · 复审（V3 复核）：W4《16 · G4 判据 3 的 BA 全重扫》修订版

- 复审对象：notes/16_g4_c3_ba_full_rescan.md（修订后 258 行）、results/16_g4_c3_ba_full_rescan.json（287,483 B，含 revision_v3）。只读对照：13 results/1632_g4_c3_stability.json、3 个留出 CSV、results/04_g4_math_attack.json。仅写本文件。
- 判词：**PASS**。上一轮 P1–P6 已逐条落实；独立重算核心 432 臂值 / 汇总 / 反事实均 0 mismatch；未引入新数值矛盾。仅 1 处非阻断措辞精度（见 §3）。

## 1. 逐条核对上一轮意见

| 项 | 核对结果 | 独立证据 |
|---|---|---|
| P1 反事实修正 | 已落实 | note L12、L213、L231、§5 L244 及 JSON conclusions.b_detail / sensitivity summary：F2=1/2 为 11/12（icam2_g0076=2706/5239）；F1 最高 265/392（B，0.676）、F3 最高 1361/2262（B，0.602）；icam2_u0126 (+,30,110) F1 617/1182 > new 98/197 与 old 45/98、F3 152/273 > new 181/364 与 old 212/403、F2 平 1/2（两臂 2/3 NG-above）；B (+,20,90) 2/3 严格胜两臂但 M_new 常数 1/2 退化（NG-basic vs new=0）。均复算一致。 |
| P2 范围/归因 | 已落实 | note 核心 2/4、§4 范围声明与 §4(b) 标 [Heuristic]/[Interpretation]；JSON conclusions.a_scope / b_attribution / evidence_grade；范围限 72 条冻结规则 + 1 反事实；改写「设计侧 guarded、留出侧退化」；补 M_new 在 F2 仅 2/12 族 benign。 |
| P3 预注册建议 | 已落实 | note §4(c) 1–6：固定面板与 a/K/选族/多重性/功效；direction_stable(f) 可机检（∀τ∈T_prereg、∀h、∀臂）；n_pos>=10 在 F2 等价 mu<=20 与 10/12 设计规则 mu>=70 冲突，给 (a)(b)(c) 三选一；BA-ERM 设计侧 guarded/固定网格/tie-break；L3/provenance 列为核心第 5 条；>=2/3 弱版须单列族数/分母。 |
| P4 §2.4 表 | 已落实 | note L171 改 L（1/2 < 211/398）；标题改「10 胜格 + 8 对照格 = 18 格」；补 b2camp200 stability/min 也等于 M_new；表内 18 格=10 W+8 L 核对一致。 |
| P5 JSON 校验字段 | 已落实 | validation.note04_n1_c3_match = {checks:27, numeric_mismatches:0, BA_quad_U_matches:27, benign_semantic_differences:10} + 语义注；与独立 D 对拍一致。 |
| P6 计数分离 | 已落实 | note §5 分列缺失类 2132/2952/1886 与全网格 BA=1/2 2792/2972/2826（差 660/20/940）；JSON oracle 增 n_all_rules_BA_eq_half；cell_tally.no_missing_class_both 增 D_semantics_ng_basic_W=12/22（保留 ng_basic_W=8/17 + 定义注）。 |

## 2. 修订后独立重算（抽查与全量）

- 核心重算：以 1632 held_quadrants 重算 144 格 × 3 臂 = 432 个臂值，与修订 JSON cells 的 quad/U/BA/missing_class/held_benign/cmp/ng 标志 **0 mismatch**；summary.cell_tally 逐项 0 mismatch。
- 关键数字复算：F2 BA=1/2 11/12，唯一非 1/2 为 icam2_g0076 2706/5239；F1 max=265/392（B）；F3 max=1361/2262（B）；F2 n_pos(mu=10/20/30/40/60)=31/15/4/1/0；F2 Erk max=55.2；设计 BA-ERM 中 10/12 规则 mu>=70；冻结 M_new 在 F2 benign 仅 g0076、icam2_g0076（10/12 退化）；icam2_u0126 near-miss F1 n_pos=3、F3 n_pos=18；对 new/old 各 2/3 NG-above（F1/F3）均与修订 note/JSON 一致。
- 表 2.1（48 行）与表 2.2（12 行）逐项仍与修订 JSON 一致（0 mismatch）；核心结论 2 的 3/3 严格胜仍为 0。

## 3. 剩余问题（非阻断）

1. **「结构不可达」措辞略宽**（note 核心 4、§4(b)(1)；JSON conclusions.b_detail iii）：冻结 M_new 在 F2 退化的是 10/12 族，因此「3/3 NG-above 胜 new 结构不可达」严格只对这 10 族成立；剩余 2 族（g0076、icam2_g0076）是实际冻结 learn 规则失败/打平（g0076 F2 learn 1/2 < new 5411/10478；icam2_g0076 learn=new，对 new 3/3 平）。建议写成「10/12 族结构性阻断；其余 2 族冻结规则实测不达」，不影响 0/3 结论。
2. **JSON revision_v3 的措辞**：changes 中写「10 win cells + 8 contrast = 18 rows」，note 写「18 格」；实际表 6 行代表 18 格，属元数据口径小疵（不影响数值）。

## 4. 限制与判词

- 仍为只读环境：未重跑 1632/13 原始脚本，未核 W4 文件写入范围（无 git）；其余数值均为本地独立重算（Fraction/Decimal；只用 stdlib）。无环境阻塞。
- **新判词：PASS**（P1–P6 已落实；核心数值与结论复核一致；上述 2 点为非阻断措辞建议，不需要再改判词或 1632）。
