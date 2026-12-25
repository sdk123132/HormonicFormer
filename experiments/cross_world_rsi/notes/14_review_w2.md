# 14 · 独立验收审稿：W2 的 14 条件承接理论（笔记 11 + JSON）

> 角色：独立复核 V1（只读 referee）｜日期：2026-12-25
> 审稿对象：notes/11_conditional_receiver_theory.md（1:30:12，307 行，55697 B）、results/11_conditional_receiver_theory.json（1:30:29，9664 B）
> 只读对照：14 的 00_CHARTER.md、PROGRESS.md、gates.json；results/ 的 C1_run1、C2_run1、C3_run1、C4_run1、C5_run1、C6_generalization_run1、C7_out_of_family、C8_out_of_family；docs 0033/0036/0038；src/conditional_receiver 的 worlds.py、receiver.py、packet.py、c7_design.py；scripts 的 c6_generalization_audit.py、c7_out_of_family_audit.py
> 写入边界：**只写本文件**；未改 11/11-json、未改 14 目录、未改他人笔记；未联网、未 git、未跑 14 的 pytest/自动化、未跑 GPU；数值用 C:\Users\MR\anaconda3\python.exe 纯 stdlib + fractions.Fraction。
> 判词：**PASS_WITH_FIXES**（形式化忠实、命题基本正确、**全部数值逐位复算对上**（33/33 ZERO_EQ、4 个有理世界精确残差、回退 MAE、C2–C5 台账）；残留 9 处轻–中级问题 N-W1..N-W9，**无阻断**）

## 0. 速览

| 项 | 结论 |
|---|---|
| **对 14 的形式化忠实度** | **忠实**。动作空间 {select, abstain, probe}、探针预算 k=1（packet.source_packet：probe_budget=1）、网格 (2,3,4,5,6)、公开点 (0,1)、留出 (2,3,4,5)、目标真值隔离（run_receiver 只 world.query(x) 且查 grid；decision_fit 在评估侧）—— 全部与 14 源码/CHARTER 一致。C0–C8 判词与 gates.json 一致（C0–C5b PASS、C6 PASS(bounded)、C7 PASS(scoped)+C7-2 BOUNDED、C8 PASS(scoped)+C8-2 BOUNDED）；**没有把 scoped 说成 general**（§6.3 还主动排除 G4 判据 2） |
| **Lemma 1** | (a)(b) **正确**（affine 与 quadratic_unit 对任意两个不同 x 精确插值 ⇒ |C_old(O_0)|≥2 恒成立；h_fb(x)=x²+(y_1−y_0−1)x+y_0 由 decision_fit 对 quadratic_unit 取首对点给出）。我精确复算六个 C2/C3 世界的 h_fb 逐点误差 [2,6,12,20]/MAE 10 与 [0,0,0,0]/MAE 0，与笔记和 14 JSON 逐值一致 ✔。**(c) 的 Δ_inh_w=0 多一个未写的前提**（见 N-W1） |
| **Proposition 1 / Remark 3.1** | **正确**（T1 + 安全选择 ⇒ 逐点 R_w(ρ)≤R_w(h_0)）。Remark 3.1 的"旧三候选下 A2 自动"论证对（affine vs quad 差是首一二次式 ≤2 根；3 个不同 x 上双一致只可能 offset/affine 同函数）；"新族并集下 A2 不自动"也对 |
| **Proposition 1′** | **正确**（有限固定类 + 有界损失 + iid + h_fb∈H：UCB(h*)≤LCB(h_fb) ⇒ 在 E 上 R_w(ρ)≤R_w(h_fb)；E 外 ≤1 ⇒ E[Δ]≥−δ）。常数 B=√(ln(2N/δ)/(2m)) 的 Hoeffding 并界对 ✔；W2 已声明 14 不适用 |
| **Proposition 2** | **正确**（R_w(ρ)=R_w(h) ⇒ Δ_tot=R_w(h_fb)−R_w(h)；精确 T1 下 =R_w(h_fb)；严格正 ⟺ R_w(h_fb)>0 ✔）。**Remark 3.2 的归因警告成立且重要**：探针匹配基线下 Δ_inh=0 ⇒ C3 的 +10 是"含探针授权的协议价值"，不是"源先验"价值 ✔ |
| **Theorem 3 / 推论 3.1** | **条件正确**（(Z0)+(Z1)+(Z2) ⇒ 弃权 ⇒ h_ρ=h_fb=h_0 ⇒ R 相等、Δ=0）。**但**：(i) 其内容 = "协议 + (Z1) 见证"，近同义反复，应标为**条件**定理（N-W2）；(ii) Δ_inh=0 需 (Z0′)（N-W1）。推论 3.1（歧义/预算耗尽亦 0 或负）正确 ✔ |
| **Proposition 4** | **正确**（伸缩和 + V≥0 ⇒ 正代次数 ≤ V_0/δ）；饱和句"之后 G=0"需"接受规则不回归"前提（N-W3） |
| **ZERO_EQ 33/33** | **独立复算通过**：C6 3/3、C7-2 3/3、C8-2 交叉 18/18 + 统一族外 9/9 = **33/33**（gain=0、new_mae=old_mae、probes=[6]、chosen∈{quadratic_unit, quadratic_unit_fallback}）。**并且 33/33 的 old_probes == new_probes == [6]（成本匹配）** |
| **4 个有理族外世界的精确残差** | **独立复算逐位对上**：15/56、25/8、68/77、25/9（并逐候选复现 offset/affine/quad/new 的每个残差）；回退 MAE 6059/560、967/112、107039/10080、8711/1120 与 14 JSON 的 12 位小数一致 ✔ |
| **11-JSON 与笔记一致** | ✔（min_residual、fallback_mae、ledger 计数、C2/C3 的 fallback 逐点误差 [2,6,12,20] / MAE 10 全部与我的重算一致） |
| **P11-COMPOSE** | 9 条必败条件**可失败**；3 复合 + 3 零对照足以判 **scoped 构造命题**（与 14 每门 3 世界一致），不足以判一般泛化；§6.3 对 G4 判据 2 的接口**诚实**（"合成世界不能充 L3"）。但有两处要修：§5.2 的 "独立生成 provenance" 措辞（N-W4）、早停路径 m≤p 的协议缺口（N-W5） |

---

## 1. 形式化忠实度（逐项对 14 的 CHARTER / 源码 / 结果）

| W2 的说法 | 14 的实据 | 判定 |
|---|---|---|
| 动作空间 A_step = {select(h), abstain, probe(x)} | receiver.py：run_receiver 三出口（len(consistent)==1 → select；==0 → abstain；budget≤0/abstain → tiebreak 或 abstain）；probe 走 max_disagreement_probe | ✔ |
| 探针预算 k=1 | packet.py：source_packet/descendant_packet 均 probe_budget=1（默认也是 1） | ✔ |
| 公开 n_0=2、网格 G=(2,3,4,5,6)、留出 H=(2,3,4,5) | worlds.py make_world：public_x=(0,1)、hidden_x=(2,3,4,5)、probe_grid=(2,3,4,5,6) | ✔ |
| 目标真值隔离 | run_receiver 只调 world.query(x)（内含 grid 检查）；decision_fit 在评估侧；packet 文档写明不得读目标真值/留出 | ✔ |
| G 与 H 交叠 {2,3,4,5}，实际只选到 x=6（∉H），是**装置事实非协议保证** | 14 的 C1–C8 所有 JSON 的 probes 全是 [6.0]（C2/C3/C4/C5 与 33 个族外格都是）；但 grid 确实含 2,3,4,5 → W2 的提醒正确 | ✔（诚实，且 §5 用 G_p=(6,7) 修正） |
| priors=(affine 3.0, quadratic_unit 1.0, offset 0.0)、probe_policy=max_disagreement、ambiguity_policy=probe | packet.source_packet：candidate_priors={offset:0.0, affine:3.0, quadratic_unit:1.0}、probe_policy="max_disagreement"、ambiguity_policy="probe" | ✔ |
| C4/C5 的 descendant_packet 增加 tiebreak_order=(offset, affine, quadratic_unit) | packet.descendant_packet 正是该 tuple，其余（prior/budget/grid）未动 | ✔ |
| C0–C8 判词：C0–C6 PASS、C5 边界（饱和）、C7/C8 族内 scoped、族外 BOUNDED=0 | gates.json：C0/C1/C2/C3/C4/C5/C5b PASS；C6 PASS(scope=bounded)；C7 PASS(scope: C7-1 in-family … C7-2 out-of-family BOUNDED)；C8 PASS(scope: C8-1 … C8-2 BOUNDED)；0033/0036/0038 判词同 | ✔（未把 scoped 说成 general） |
| C2 总差 10（affine_neg +10）；active 2；OLD 10/0/10、RECEIVER 0/0/10 | C2_run1：diffs/…；active_worlds=2；affine_neg OLD 10→RCVR 0、quadratic_shift 0→0、offset 10→10（两臂皆弃权） | ✔ |
| C3 总差 10（c3_affine +10；c3_quadratic、c3_const 0） | C3_run1：diffs {c3_affine 10, c3_quadratic 0, c3_const 0}、total 10 | ✔ |
| C4 后代总差 10（offset）；C5 G0→G1=10、G1→G2=G2→G3=0，C5_SATURATED_AFTER_G1 | C4_run1 total_diff=10（c4_offset PARENT 10→DESCENDANT 0）；C5_run1 gen_diffs 同、verdict=C5_SATURATED_AFTER_G1 | ✔ |
| C5b B2 33.95、C7-1 22.1（MAE 全 0）、C8-1 11.103391/30.259432/28.484028 | PROGRESS/0036/0038 | ✔ |
| C6 三族外世界全 0（B2_GENERALIZATION_BOUNDED）；C7-2 3 世界 0；C8-2 交叉 18 + 统一族外 9 全 0（C8_GENERALIZATION_BOUNDED、cross_regression=false） | C6_generalization_run1 / C7_out_of_family / C8_out_of_family 逐项 | ✔ |
| C1 no_budget_affine（k=0 弃权）是 T3 失败时的正确弃权 | C1_run1 cases.no_budget_affine：abstained=true、trace=[consistent=affine,quadratic_unit, ambiguous_without_probe] | ✔ |

**结论**：W2 对 14 的动作空间 / 预算 / 隔离 / 判词的描述**逐项与 14 的冻结工件一致**；没有把 scoped 说成 general（§2 表用"检验什么 / 不检验什么"两列，§6.3 还写明 C2/C3/C7-1/C8-1 不能充 G4 判据 2 的 L3 证据）。

---

## 2. 命题正确性（我的独立复核）

### 2.1 Lemma 1
- (a)：affine 与 quadratic_unit 各 2 参数、对任意两个不同 x 精确插值（fit_candidate 用 _two_distinct 的首对）；offset = 两点均值，精确 iff y_0=y_1 ⇒ |C_old(O_0)|≥2 恒成立 ✔。
- (b)：decision_fit 对 chosen=None 用 quadratic_unit 在 decision.observations 上拟合；observations 按插入序公开在前（0,1）→ _two_distinct 恒取 (0,y_0),(1,y_1) ⇒ h_fb(x)=x²+(y_1−y_0−1)x+y_0，与探针无关 ✔（14 trace 里 "fallback=quadratic_unit" 一致）。
- 数值：[2,6,12,20]/MAE 10（affine_neg、offset、c3_affine、c3_const）与 [0,0,0,0]/MAE 0（quadratic_shift、c3_quadratic）——**我用 Fraction 复算完全一致** ✔。
- **(c) 多一个未写前提**（N-W1）：Δ_tot=0 对；Δ_inh_w(k)=0 还需 h_0^(k)=h_fb。

### 2.2 Proposition 1 与 Remark 3.1
- (A2) 保留正确；"若 |C_E(O_*)|=1 且 T1（f_t∈F_E）则自动"——在 14 的候选族（线性/二次拟合对 2 个整数点精确插值）下对；作为一般陈述需"该族的拟合在真实函数于族内时精确复现它"这一条（W2 的措辞"Res_{O_*}(f_t)=0≤τ"已隐含）。
- Remark 3.1 的根数论证**正确**：affine vs quadratic_unit 差为 x²+(…)−(…)= 首一二次式 ⇒ ≤2 实根 ⇒ 3 个不同 x 上不能同为零；offset vs quadratic_unit 同；所以 3 点上双一致只能是 offset/affine 同函数 ⇒ 在 holdout 上同函数 = f_t（T1）⇒ A2 自动 ✔。新族并集下不自动（例如 rational_quad 与 quadratic_unit 差分子为 3 次式）✔。

### 2.3 Proposition 1′
把 LCB/UCB 定义、argmin、判定与证明逐行复核：Hoeffding 并界给 P(E)≥1−δ ✔；E 上 R_w(h*)≤R̂(h*)+B≤R̂(h_fb)−B≤R_w(h_fb) ✔；E 外差 ≤1 ⇒ E[Δ]≥−δ ✔。**正确**。W2 的"诚实标注"（非 14 实现；14 是有界外 MAE 且非 iid）✔。

### 2.4 Proposition 2 与 Remark 3.2
- 结论正确；严格正 ⟺ R_w(h_fb)>0（因 R_w(h)=0，且 R_w≥0）✔。
- Remark 3.2 的归因：探针匹配 h_0^(1) 在 affine/quadratic 旧族世界会同样在 x=6 唯一确定 f_t ⇒ R_w(h_0^(1))=0 ⇒ Δ_inh=0，Δ_tot=10 全来自探针授权项 ✔。14 的 C2/C3 offset 世界上两臂都弃权 ⇒ 0 ✔。**这段是全篇最有价值的"自我限缩"**。

### 2.5 Theorem 3、推论 3.1、Remark 3.4
- 逻辑：若 14 协议且终止时 C_E(O_*)=∅，则按协议（len==0 → abstain）不会 select，也不进 tie-break；输出回退；由 (Z2)/Lemma 1(b) = h_fb，由 (Z0)/Lemma 1(a) = h_0 ⇒ 风险相等 ⇒ Δ_tot=0 ✔。**无循环**：若 receiver 在更早的 O 上 select，则 |C_E(O)|=1≠∅，与 (Z1) 矛盾（可加一句说明，N-W2）。
- **性质**：(Z1) 是"要验证的前提"，定理给的是"给定 (Z1) 后的精确等号"。对外引用须带"条件于 (Z1) 见证"（N-W2）。
- 推论 3.1 覆盖了 T3 失败/耗尽、或唯一但风险同 → 0；tie-break 选到更差 → 负 ✔。
- 唯一的问题仍是 Δ_inh=0 的 (Z0′)（N-W1）。

### 2.6 Proposition 4
伸缩和、V≥0、次数 ≤V_0/δ 正确 ✔；"之后任何同协议代际更新 G_gen=0"需"接受规则只接受不回归"（N-W3）。

---

## 3. 独立数值/机检复核（全部对上）

| 量 | W2 的笔记 / JSON | 我的独立重算 | 一致 |
|---|---|---|---|
| K₊/…（无）——改为 h_fb 逐点误差（6 个 C2/C3 世界） | [2,6,12,20]/10 与 [0,0,0,0]/0 | 同（Fraction） | ✔ |
| c6_denom_shift 残差 offset/affine/quad/new | 7/6, 15/8, 255/8, 15/56 | 同 | ✔ |
| c6_quad_numerator 残差 | 97/18, 25/8, 215/8, 215/56 | 同 | ✔ |
| c6_far_pole 残差 | 1037/495, 17/11, 347/11, 68/77 | 同 | ✔ |
| c7_denom_shift_quad 残差 | 545/54, 95/18, 445/18, 25/9 | 同 | ✔ |
| 4 个 min 残差 | 15/56, 25/8, 68/77, 25/9 | 同 | ✔ |
| 4 个回退 MAE | 6059/560, 967/112, 107039/10080, 8711/1120 | 同；且 = JSON 的 10.819642857143/8.633928571429/10.618948412698/7.777678571429 | ✔ |
| C6/C7-2/C8-2 的 old_mae=new_mae、gain=0 | 同 | 同（33/33 格） | ✔ |
| ZERO_EQ 计数 | C6 3/3、C7-2 3/3、C8-2 27/27 = 33/33 | **33/33** | ✔ |
| old_probes / new_probes | "各 1（x=6）" | 33/33 均 == [6.0]（**成本匹配**） | ✔ |
| C2/C3/C4/C5 的总差与逐世界 | 10/10/10、G0→G1=10 其余 0 | 同（读 C2–C5_run1） | ✔ |
| 11-JSON 与笔记一致 | —— | 逐字段（min_residual_exact、fallback_mae_exact、ledger counts、fallback_each_x）同 | ✔ |

**存疑项已排除**：C7-2 的 new_chosen="quadratic_unit" 在 c7 审计实现里 fallback 也叫 quadratic_unit ⇒ 仅凭字段名分不清"选"还是"回退"。我补了核验：c7_denom_shift_quad 上 quadratic_unit 在 O_* 的残差 = **445/18 ≫ τ** ⇒ 不可能 select ⇒ 必是回退 ✔（exp/sqrt 两世界浮点残差 ≈25.8 / 31.7 ≫ τ ⇒ 同样）；再结合 0036 的"均回退 quadratic_unit" ⇒ W2 的读法正确 ✔。

---

## 4. 问题清单（均为轻–中级；**无阻断**）

**N-W1（中低｜逻辑｜Lemma 1(c) 与 Theorem 3 的 Δ_inh_w=0 缺前提）**
- Lemma 1(c) 说"对任意世界 w 与任意 k，若 RECEIVER 终止于弃权，则 R_w(ρ)=R_w(h_0)、Δ_tot_w=Δ_inh_w=0 精确成立"。Δ_tot=0 成立；但 Δ_inh_w(k):=R_w(h_0^(k))−R_w(h_ρ) 要 =0 还需 **h_0^(k)=h_fb**（h_0^(k) 是"同 k 次探针"的无遗产基线，它不一定回退）。反例：若 F_E 新增一族使 |C_E(O_*)|=2 而 |C_old(O_*)|=1，则 h_0^(k) 会 select 旧候选（风险一般 ≠ 回退），RECEIVER 弃权 → Δ_inh≠0。不是 14 现有世界，但定理陈述要成立须补前提。
- 修法：Lemma 1(c) 与 Theorem 3 加 **(Z0′)** "h_0^(k) 亦终止于回退 h_fb"，或只在 h_0^(k)=h_fb 时定义 Δ_inh。
- 事实：14 的 33 个族外格里 **old_probes == new_probes == [6.0]**（我核过 33/33），两臂走同一 "probe→C=∅→fallback" 路径 ⇒ Δ_inh=Δ_tot=0 且探针成本也匹配（建议写出来）。

**N-W2（低｜"Theorem 3 的实质"要标为条件定理）**
- (Z1) 是"终止观测集上 C_E(O_*)=∅"，而 14 协议规定 C=∅ → abstain ⇒ Theorem 3 的一步是协议的近同义反复；理论内容 = (Z1 见证) + (协议)。W2 已写"先给可直接检查的条件、再给台账机检"（诚实），但建议标题/首句写"**条件**定理：给定 (Z1) 的见证"。同时写明：(Z1) 是评估者可独立验的算术命题（4 格给 Fraction 见证），不由 receiver 自我报告充当；并加一句"若 receiver 在更早的 O 上 select 则 |C_E(O)|=1≠∅，与 (Z1) 矛盾 ⇒ 无循环"。

**N-W3（低｜Prop 4 饱和句缺前提）**
- "当某代已使 V_g=0（或已达最小可达风险）之后任何同协议代际更新 G_gen=0" 需要**接受规则不回归**（14 的 D3/D4 not-worse）。补："设接受规则只在 V_{g'}≤V_{g'−1} 时接受（14 判据）"。否则可达最小后一代替换使 V 回升 → G<0≠0。

**N-W4（低｜§5.2 "独立生成 provenance" 与 §6.3 自相矛盾）**
- §5.2 第 3 条写"两套目标世界（预注册、先冻结、**独立生成 provenance**）"；§6.3 明写"14 的 C2–C8 读数不是 L3 独立实验 provenance（同出合成生成器）；不能作为 G4 判据 2 的 MET 证据"。W_comp⁺/W_null⁰ 仍是同一合成生成器（新参数/新名）⇒ "独立生成 provenance" 会被读成 L3。**改**："各自新的生成 id / 新参数向量（**非 L3 非同实验 provenance**；仍属合成生成器）"。

**N-W5（低中｜P11-COMPOSE 的"可证伪"在早停路径上有空隙）**
- 论证用"m=4>p=3"；但协议第 1 条是"|C_E(O)|=1 就 select 并停"——若第 1 次探针后（m=3）恰剩 1 个变体，会在 m=p=3 时 select 一个**零残差自由度**的插值器（F5 的"p≥m 拒收"是候选级、不是接收器级）。当前网格下不会发生（m=3 时 3 参数族对 3 点可解 ⇒ |C_E| 通常=全部 225 变体），但这是自动性质非协议保证。
- 修法：加硬规则"**m ≤ p 时禁止 select（判 UNFALSIFIABLE_INTERPOLATOR）**"，或写死"必须做完 k=2 次探针才允许 select"。

**N-W6（低｜§6.3 一句事实不准）**
- "14 的 C2/C3/C7-1/C8-1 的'三个未见族'由同一生成族换参数产生"：对 C7-1（rational_quad 三参数）与 C8-1（同支三参数）对；但 **C2/C3 的三世界分别来自 affine / quadratic_unit / offset 三个不同旧族**（affine_neg/quadratic_shift/offset；c3_affine/c3_quadratic/c3_const），不是"同一生成族换参数"。改一句即可（实质结论不变：都同出合成生成器）。

**N-W7（低｜C7-2 的 chosen 名歧义，建议把核验写进去）**
- 因 c7 审计的 fallback 也叫 "quadratic_unit"，JSON 的 new_chosen 不能凭名分辨"选"或"回退"；W2 的 ZERO_EQ 谓词接受两者并注明。建议补一句"quadratic_unit 在 O_* 的残差 445/18≫τ ⇒ 必为回退"（便宜，消歧）。

**N-W8（低｜措辞）**
- §1.1 "（14 的 14 个族内/族外世界均为如此）" 会被读成"14 个世界"；14 号的世界远多于此。改"（14 号 C0–C8 的全部世界均为确定性无噪）"。

**N-W9（正面，建议补写）**
- 33 个族外格的 old_probes == new_probes == [6.0] ⇒ **零是质量+探针成本都匹配的零**（不是靠少花探针）。W2 只写"探针 ≤1"，建议写明 old 也各 1 次。

（另：C6 的 ZERO_EQ 因 JSON 无 new_chosen 字段而退化为 (gain, mae, probes) 三项——W2 自己写明了"where the field exists"，且 0033 §5 明写"新旧两臂都弃权并回退 quadratic_unit" ⇒ 可接受；建议表里注明 C6 少一字段。）

---

## 5. P11-COMPOSE 的验收与 G4 判据 2 接口

- **9 条必败条件**逐条可失败（F1 覆盖不足→0、F2 零对照泄漏→REGRESSES、F3 歧义、F4 探针-only（要求至少 1 世界 Δ_inh(2)>0）、F5 p≥m、F6 网格外索引、F7 模板泄漏、F8 预算膨胀、F9 过度声明）✔；F4 是**关键设计**（避免重犯 C3 的归因错误）✔；F9 明确"只限预注册闭包"✔。
- **3 复合 + 3 零对照是否够**：足以判 **scoped 构造命题**（14 每门 3 世界的惯例 + 零对照挡"任意函数都套"）；**不足以**判一般/统计泛化（W2 自己也只说 scoped、只作"可证伪测试"）。P11 不是判据 2 的独立世界 ✔（§6.3）。
- 与 13 G4 判据 2 的接口**诚实**：§6.3 写明 14 的 3 个"未见族"不是 L3 独立实验 provenance、C6/C7-2/C8-2 也不能充当判据 2 的留出世界；"T1–独立性权衡"的观察（要独立 provenance 就会破坏 T1）与 1634/1635 的 L3=0、K07 0/4 一致 ✔。**唯一要改的是 §5.2 的"独立生成 provenance"字样（N-W4）**。
- 设计细节核对：探针网格 G_p=(6,7) 与留出 (2,3,4,5) 显式不交（修正 14 的交叠风险 ✔）；k=2 ⇒ m=4>p=3 ✔；离散索引网格 5×3×3、基对 5 个预注册 ✔；两套世界参数/名/向量与历史双重不重合（D1）✔。

---

## 6. 判词与"对外最值得引用的 2 条"

**判词：PASS_WITH_FIXES**（形式化忠实、命题正确/条件正确、**数值全部复算对上**、**无阻断**；建议改 N-W1..N-W8、补 N-W9）。

**对外最值得引用的 2 条（精确到命题号）**：
1. **Lemma 1 + Theorem 3（弃权型结构性零，条件于 (Z1)）**：在 14 的确定性协议下，h_fb(x)=x²+(y_1−y_0−1)x+y_0 只由公开点 (0,1) 决定、与探针无关（Lemma 1(b)）；若终止观测集 O_* 上 C_E(O_*)=∅（min_{h∈F_E} Res_{O_*}(h)>τ，给出精确见证）、基线弃权（|C_old(D_t)|≠1，由 Lemma 1(a) 自动）、回退与基线同（Lemma 1(b)），则**逐世界精确** R_w(ρ)=R_w(h_0)、Δ=0（Theorem 3）。配 33/33 台账（ZERO_EQ，含成本匹配）。*限定*：确定性、无噪、精确一致集；4/33 精确见证、29/33 为审计代码路径+台账；**不是** 01 minimax 结构零。
2. **Proposition 2 + Remark 3.2（严格正的充要条件 + 归因警告）**：精确 T1 下 Δ_tot_w = R_w(h_fb) − R_w(h)，故**严格正 ⟺ 基线回退在该世界不精确（R_w(h_fb)>0）**；且在探针匹配基线 h_0^(k) 下 in-family 的 Δ_inh 可 =0 ⇒ 14 的 C2/C3 的 +10 是"含探针授权/网格的承接协议"的价值，**不能**读作"源先验正迁移"。
   *备选可引*：Proposition 1（T1 + 安全终止选择 ⇒ 逐点无负迁移）；Proposition 4（固定世界集/表示类下正代次数 ≤ V_0/δ）。

---

## 7. 复核记录（要点）
| # | 算例 | 结果 |
|---|---|---|
| 1 | 读 14 源码：worlds.fit_candidate / receiver.run_old/run_receiver/decision_fit / packet.source_packet/descendant_packet | 协议、预算 k=1、网格、priors、tiebreak 均与 W2 描述一致 ✔ |
| 2 | Fraction 复算 6 个 C2/C3 世界的 h_fb 逐点误差 | [2,6,12,20]/10 与 [0,0,0,0]/0 ✔ |
| 3 | Fraction 复算 4 个有理族外世界 4 候选残差 | 与 W2 表逐项一致；min 15/56, 25/8, 68/77, 25/9 ✔ |
| 4 | Fraction 复算 4 个回退 MAE | 6059/560, 967/112, 107039/10080, 8711/1120；= 14 JSON ✔ |
| 5 | 独立算 ZERO_EQ（C6 3 + C7-2 3 + C8 cross 18 + C8 oof 9） | **33/33** ✔；old_probes==new_probes==[6]（33/33）✔ |
| 6 | 读 C2/C3/C4/C5_run1 的 OLD/RECEIVER/DESCENDANT/PARENT/gens 与 diffs/total_diff | 10/10/10/…；gen_diffs G0→G1=10 ✔ |
| 7 | 读 gates.json、0033/0036/0038、C1_run1 | 判词与 W2 §2 一致；C1 no_budget_affine 弃权 ✔ |
| 8 | 补核：c7 三世界的 quadratic_unit 残差 445/18 / ≈25.8 / ≈31.7 ≫ τ | "quadratic_unit" 必为回退 ✔ |

**未做的检查（诚实标注）**：未重跑 14 的 pytest/脚本（只读）；未对 29 个非有理族外格逐格做精确残差（与 W2 同）；未复核 C7-1/C8-1 族内 9 世界的逐值（引 0038）；未审查 14 的预注册文档 0006/0010/0014/0019/0035/0037 全文（只读其对应的结果/判词与 gates）；未验证 P11-COMPOSE 的实验可行性（设计文档，无数据）。

---

*本文件是独立复核 V1 在 2026-12-25 对 W2 的 11 号笔记与 JSON 的验收写入（本轮唯一写入）。11 的 md/json、14 目录、他人笔记均未改动。*
