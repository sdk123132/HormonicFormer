# 18 · 独立验收：W4《16 · G4 判据 3 的 BA 全重扫》

- 被审：notes/16_g4_c3_ba_full_rescan.md（243 行）、results/16_g4_c3_ba_full_rescan.json（144 格）。只读对照：13 results/1632_g4_c3_stability.json、3 个留出 CSV、results/04_g4_math_attack.json 的 n1_c3、04 notes/04_g4_math_attack.md §2、13 docs/1634。
- 方法：独立只读 Python（stdlib；Fraction/Decimal）重算全部格、汇总、oracle 与反事实；未联网/git/GPU，未改被审文件（仅写本文件）。
- 判词：**PASS_WITH_FIXES**。核心重扫读数与「BA 下 3/3 严格胜 = 0」成立；但归因/反事实叙述与自身 JSON 矛盾并遗漏关键近失，预注册建议尚不完整。

## 1. 已核验通过

- 432 臂值 / 144 格：独立重建 quad、U、BA(M6)、missing_class、held_benign；432/432 与 W4 cells 一致（仅 U 字符串 0/1 写成 0 等 30 处格式差异，数值一致）；quad 和=200、U==1632 held 0 错；1632 held_benign 字段 vs 象限推导 432/432 一致。
- CSV 独立重建：12 族 × 6 唯一规则 × 3 留出 = 216 个 quadrant（按 4 tie-break 重复核 432 次）0 错；F2 Erk 最大=55.2，mu>=60 时 F2 正类=0。
- U 对拍：win_table_all_tiebreaks 96/96 一致；U raw 3/3 = stability 3 / min 0 / max 5 / box_center 4 及家族集合与 1632 criterion_counts 一致。
- 汇总：cell_tally（new 25/108/11，NG 8/0；old 44/24/76，NG 17/10）、per_held_family、48 行 family_tiebreak_tally、learn BA 分布（115/144=1/2，91 missing，29 held_benign）全部与独立重算一致；表 2.1（48 行）、2.2（12 行）、2.3 数值逐项一致。
- D 27 格：BA/quad/U 27/27 一致，tally 一致；D benign == 非缺失类 27/27；与 1632 held_benign 同 17/异 10；按 D 语义 NG-basic=12/22、above-chance=0/10，与 note §3 一致。
- 具体格：icam2_g0076 F1 learn 827/1395 vs old 831/1508；F3 71/132 vs 9239/17822；F2 171/338 vs 108/199（L）；b2camp200 F1 105/199（n_pos=1）vs 631/1302；icam2_u0126 对 new F1 197/396 vs 98/197、F3 185/372 vs 181/364；均与 JSON/1632 一致。10 个对 old NG-above 胜格与 8 个对 new NG-basic 胜格名单一致。
- oracle/反事实数值：F1 85/124、F2 173/199、F3 319/398；缺失类 2132/2952/1886；基线 BA；12 族 design-BA-ERM 的 design_BA 与 held_BA 全部复算一致（设计数据选取，无留出泄漏）。输入 sha256 5/5 一致。

## 2. 问题（按严重度）

### P1 高 · 反事实叙述与自身 JSON 矛盾，且漏报 2/3 双腕 NG-above 近失
位置：note L12、L213、L231；JSON conclusions.b_detail；对照 sensitivity.descriptive_BA_ERM_on_design_counterfactual.results。
- 「全部 12 族 F2 held BA 都是 1/2」不成立：11/12；icam2_g0076 F2=2706/5239（0.5165，design 规则 +,280,10）。自身 JSON 已写 2706/5239。
- 「F1 最高约 0.62、F3 最高约 0.62，远未同时胜两臂」不成立/误导：F1 最高 265/392（族 B）=0.676，F3 最高 1361/2262（B）=0.602；且 icam2_u0126 的 design-BA-ERM 规则 +,30,110 对两臂取得 F1 617/1182 > new 98/197 与 old 45/98、F3 152/273 > new 181/364 与 old 212/403，F2 平 1/2；两臂均 benign → F1/F3 为 NG-above-chance 严格胜，即 2/3 胜两臂。B 亦 2/3 胜两臂（F1/F3，但 new 臂常数 1/2，NG-basic=0）。
- 影响：「把目标改成 BA 也救不了现有夹具」「远未同时胜两臂」不成立；反事实实际把失败定位到 F2 支持（F2 平 1/2），而非笼统夹具上限。
- 修法：改为「11/12 F2=1/2（icam2_g0076 2706/5239）」；补报 icam2_u0126 的 2/3 双腕 NG-above 近失；改正 max；重写归因。

### P2 中 · 因果/范围过强
位置：L12、L207–214、L236。
- 「现有夹具不能产生判据级非退化正胜出」只验证了 1632 的 72 条冻结终态规则（144 格）与 1 个描述性反事实，不是夹具/假设类层面的不可能；L236 自认未重跑修改器/未生成新候选。
- 「主因夹具上限、次因修改器目标错配」是描述性解释而非因果识别（无因子实验），且 P1 的反事实 2/3 近失说明修目标确有实质改善；应标 [Heuristic]/[Interpretation]。
- 「M_learn…恒预测低」不精确：设计族规则是 guarded，设计上不恒预测低；是留出侧退化。F2 比较臂 M_new 只在 g0076、icam2_g0076 两族 benign（10/12 族在 F2 退化），这正是「双 held_benign 3/3 胜 new」的结构瓶颈，应写明。
- 修法：结论限定为「1632 冻结规则 + 本反事实」；把归因降级为描述性/启发式。

### P3 中 · 最小预注册建议「可失败但文本不完整/部分不可行」
位置：L13、L216–221。
- 「>=2 个（共 >=3 个）设计族」未定义分母/选族方式；12 族面板下 >=2/12 偏弱且无多重性控制。应预注册确切面板与计数阈值/功效。
- 「方向不随 tie-break 翻转（min/max 不翻盘）」不可机检：未定义逐族/逐留出/聚合。
- n_pos>=10 依赖规则 mu：F2 n_pos 在 mu=10/20/30/40/60 分别 31/15/4/1/0 → 对 F2 等价于 mu<=20；而 design-BA-ERM 反事实 12 族中 10 族 mu>=70。若同时对对照臂要求双 held_benign，冻结 M_new 在 F2 的 10/12 族为退化 → 3/3 NG-above 胜 new 结构性不可达。须固定留出标签阈值（独立于规则）或明确门槛失败处理/重训对照臂。
- BA-ERM 修改器需补：设计侧 guarded/benign 约束、固定候选网格与 tie-break。
- 独立 provenance（L3=0）只在 §4(c)(3)，未进核心最小清单；沿用同实验三条件时只能 scoped，不能当字面判据 3。
- 「>=2/3 弱版」若预注册需明确族数；当前反事实仅 icam2_u0126 一族的 NG-above 2/3 胜两臂（阈值 >=2 族仍失败）。
- 结论：方向合理、原则上可失败；但按现文本不足以作为可直接执行的预注册，须补上述 6 点。

### P4 低–中 · §2.4 表错误
- L171：b2camp200 F2 的「差」应为 L（1/2 < 211/398），当前写 T；对应 JSON 单元格 cmp_old=L。
- L162 标题「10 格」但表含 L/T 对照行（g0076 F2×4、b2camp200 F3×2、F2×2，共 18 格）；应标「10 胜格 + 对照」或拆分。
- L11/L173 括号只说 icam2_g0076 规则=new；b2camp200 stability/min 也=new（微）。

### P5 低 · W4 JSON 校验字段自述矛盾
validation.note04_n1_c3_match = {checks:27, mismatches:10, detail:"...benign all match..."}；实际 BA/quad/U 27/27 全对，benign 语义差异 10（同 17）。应把 mismatches 改名 benign_semantic_differences=10 或改 detail。

### P6 低 · 数值措辞
- L230「2132/2952/1886 个规则为缺失类（BA=1/2）」缺失类数正确，但全网格 BA=1/2 的规则数为 2792/2972/2826（非缺失类但常数预测也记 1/2）；建议区分。
- L198「按 D 语义 NG-basic=12/22」与 JSON summary.cell_tally.*.no_missing_class_both.ng_basic_W 的 8/17（仍用 1632 held_benign）命名冲突；应加字段/脚注。

## 3. 对 13 判据 3 的建议评价
- 1635 判据 3 还差「固定 tie-break 下 >=2 族 3/3 且留出非退化」；W4 的 BA 主指标 + (M6) + 双臂 + NG-above 方向正确且更严，作为新单元建议合理。
- 但「>=2 族 3/3 胜两臂」需先解决 P3 的面板/多重性/对照臂退化/F2 支持可行性；否则可能结构性不可达或阈值过松。
- 不建议在本轮修改 1632 判词（W4 未改；正确）。

## 4. 局限
- 未重跑 1632/13 原始脚本，只读其冻结 JSON 与 CSV；未核 W4 的文件写入范围（无 git）；其余核验均为本地独立重算。无环境阻塞项。
