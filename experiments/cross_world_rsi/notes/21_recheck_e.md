# 21 · 复审 E 的 V2 修订（Verifier V2，只读）

- 角色：独立复核 V2（只读）。**唯一写入本文件**；未改 src/tests/results、notes/05、07 或 01/02/03；未联网、未 git、未写 13/14、未跑 GPU。复核在 %TEMP%\e_recheck_* 与 %TEMP%\e_recheck_mut 的临时副本上进行，不属交付物。
- 对象（现盘）：src/lineage_check.py（101 844 B，ReadAllLines 计 2135 行，SHA-256 前 16 位 399EA0983F921848）、tests/test_lineage_check.py（50 358 B，1062 行，EEC692060F576B53）、results/lineage_check.json（144 047 B，SHA-256 9173F9B5CEF8BA208ABB91FB5FC7867E24426E8AC42B26E47D2FF7057CDABEDE）、notes/05_machine_checks.md（32 610 B，270 行）。
- 方法：隔离临时副本重跑脚本与 pytest；自写 Fraction 代码独立复算（不 import 被审模块）；7 个变异测试；源码/JSON/笔记静态扫描；对照 07_review_e.md §6–§8 逐条核销。

## 判词

**PASS（无阻断）**。07 §6–§8 的 3 条最低补强全部落实，H1–H4 / M5–M8 / L9–L12 逐条核销（§2）；重跑 **94/94**、**54 passed**、JSON **逐字节一致**（SHA 复现）；新数值 21 项与我的独立重算一致（A 定理 2 全 7 项、02 命 3(b) 全网格、PAC-Bayes n=8/16 的 eta 与 P(E) 两个分数逐位相同、非对称目标类、饱和/噪声、多代、D4 余量）。残余 3 项**非阻断**小项（§5）：JSON check 91 名称仍是旧口径「01 用 |p_S−p_t|/2」；pt_certificate_ok 无 False 断言（变异 MUT4 存活）；n=16 的 Gibbs 均值 JSON 只存 approx。

---

## 1. 复跑与指纹（只读）

| 项 | 我的结果 | 与 05 §8/§10 对照 |
|---|---|---|
| python src\lineage_check.py | checks: 94/94 passed；3.63 s | 94/94 ✓；约 3.5 s ✓ |
| pytest -q（临时副本，-p no:cacheprovider） | 54 passed，18.05 s，exit 0 | 54 passed ✓（时长为本机读数） |
| 重跑 JSON vs 原盘 | SHA 均 9173F9B5…DABEDE；144 047 B | ✓ 逐字节一致 |
| 字面量/死代码扫描 | «"passed": True» 0；baseline_inf_sup_equal 0；sigma_terms_cancel 0；n_combos_ttt / zt_gain_value / use_prev / lam_hi 全 0 | ✓ 已清净 |
| 禁用记号扫描 | random / time / datetime / requests / urllib / socket / subprocess 全 0；imports = fractions、math(comb,factorial)、pathlib、json | ✓ |
| 文件指纹 | src 399EA0983F921848 ✓；tests EEC692060F576B53 ✓；JSON SHA ✓ | 一致（行数 2135/1062 vs 笔记 2136/1063，仅计数口径差 1） |
| 94 条分布 | 零迁移 36 + 正迁移 23 + 制度不变 17 + 谱系 11 + A 定理 2 共 7 = 94（tests 亦断言 (36,23,17,11,7)） | ✓ |
| 旧值回归 | n0 表（1:1/16,1/8,3/16；2:7/64,3/16,15/64；3:37/256,7/32,63/256；4 闭式）、n1 表（0/7/128/3/32/15/128，2^30/2^18）、E 形态、点态 (1/4,−1/32,7/64)、Δ_n（8277/80200 等）、C=5/4、11/10、TV=1/20、1/40、阈值 1592/425 与夹逼 3.78086548/3.82803815、transport-prior −77/1335/−1823/32080、II（coincident 0 唯一 lr2；separated 7/8、5/2、q*=8/13；T=2 7/4；延迟 0）、LIN 567/128、339/128、−117/128、6/−2/−18、c*=189/128、113/128 | 全部与 07 复算值相同（无回归） |

## 2. 对照 07_review_e.md §6–§8 的逐条核销

| 07 编号 | 要求 | V2 现状（读代码/笔记/JSON 核实） | 判定 |
|---|---|---|---|
| **H1** | §5 不得称 03 定理 2 实例；73/74 恒真去掉 | 05 §5 改题「谱系『接受闸门收益玩具』（自洽玩具，不检验 03 定理 2 / Lemma 2 / Def 5）」，JSON lineage_rsi.scope_note 同；新增 check 87（D4 余量纯有理：e<11/4 ⇒ e⁴<14641/256<60 ⇒ ln60>4 ⇒ c₄>√2>7/5 ⇒ δ+c₄>19/10>u=1；α=13/256>1/60）；旧 73 改为「逐模式 Γ=Σ_gγ_g=Σ_j w_j v_j A_j 恒等 + 8 模式集合 == DP 分布支撑」（由 lin_pattern_gamma 独立算两路）；旧 74 改为「E[Γ₃]=Σ_g E[γ_g]=6·power」 | 落实 ✓ |
| **H2** | 02 命题 5 未做应删/标注 | 05 正文与 §7 表均无「覆盖 κ」行；列入 §7 末「未机检（显式）」+ 核心结论 4 + meta.scope.not_machine_checked | 落实 ✓ |
| **H3** | λ* 不可称 02 命 3(b) | §3.6 拆 (a)(b)：命 3(b) 显式映射 b0=41/100、r_S=2333/8020、ε_B*=11665/16441、λ_cert=9552/11665、12 点网格 M_B>0⇔ε_B>ε_B*；λ* 标 02 猜想 1；check 58/59 + JSON certificate_margin_02prop3b（equivalence_ok、note） | 落实 ✓ |
| **H4** | PB 段降级与不可证伪 | §3.4 改「自洽精确二项并界（非 02 引理 2/定理 2，不含 KL）」；n 扩到 8/16：η_max=1/2、5/16，P(E)=0.99530、0.98010<1；新增 η 最小性、对抗后验紧界（max=0 且取等）、check 53 非平凡性；n≤4 平凡如实写 | 落实 ✓ |
| **M5** | 负向/语义断言、快照≠语义 | tests：zt_bound_ok 5 个 False（L122–128）；pt_eta_is_valid 5 个 False（L417–423）；lin_saturation_predicate 4 个 False（L712–717）；lineage_section(sat_rho=2) 负向注入（L778–784）；n0 表 bound 公式断言；gate α/power/η、n=16 的 max_excess 写进断言（L914、L967、L1012–1018） | 基本落实 ✓（7 个变异抓 6 个，见 §4；pt_certificate_ok 例外 → R2） |
| **M6** | 字面量/死代码 | 6 处 passed:True 与两处 True 标志删除（grep 0）；no_gate 情景由 sum(values) 算；scenarios.passed 改 bool(ok_*)；4 项死代码删净 | 落实 ✓ |
| **M7** | γ/Γ 口径统一 | lin_saturation / lin_pattern_gamma / lin_gate_expectation 统一 γ_g=Σ_{j≤g} v_j A_j、Γ_G=Σ_gγ_g=Σ_j (G−j+1)v_jA_j；饱和 γ 从 1 起（1,3/2,7/4,15/8,31/16,63/32,127/64,255/128；Γ_8=1793/128）；隔代噪声 γ=[1,−2,−7/4,−19/4,−75/16,−123/16]、Γ_6=−159/8；全噪声 γ_g=−3g、Γ_6=−63；docstring 与 05 §5 同改 | 落实 ✓ |
| **M8** | 「定理实例」措辞 | 05 §2/§7 改「有限小世界实例（非一般性验证）」；表头 tau=TV(L₀,L₁)=τ_E（E 取全样本时）；标注 G_max=τ/4 与 ε=0 全 0 为世界对称性等式；check 01–16 名称亦注明 | 落实 ✓ |
| **L9** | check 31 过拟合、ok_tight | 32 改「sup G=0（全部 2¹⁶ 个 G≤0；本对称世界进一步全 0）」；新增 check 31 非对称目标类（只检 ≤ 界与 ε=0 sup=0） | 落实 ✓ |
| **L10** | Cor 1′ 字面量 | check 36：17 点随机化网格，两族各自枚举 sup、逐点相等、inf sup=1/2、确定性 3/4；families_equal_on_grid 为计算值（JSON 有 grid_points=17） | 落实 ✓ |
| **L11** | coincident 唯一性 | check 60–62 在 q∈{1/2,3/4,1} 全断言唯一 argmin φ≡lr2 | 落实 ✓ |
| **L12** | 未覆盖清单 | 05 §7 表后「未机检（显式）」行 + meta.scope.not_machine_checked + meta.scope.self_consistent_toys | 落实 ✓ |
| **§8-1** | 逐条可证伪 + 删恒真 + bound/α/η 进断言 | 见 H1/M5/M6 | 落实 ✓（余 R2） |
| **§8-2** | 三处过度声明按事实改写 | 见 H1/H2/H3 | 落实 ✓ |
| **§8-3** | 补 A 定理 2 小世界核验 | 新增 theorem2_section，check 88–94 共 7 条全 P；JSON 顶层 theorem2_t1_failure（5 组） | 落实 ✓ |

## 3. 新 check 的独立复算（自写代码；不 import 被审模块）

| 项 | 笔记/JSON | 我的独立复算 | 一致 |
|---|---|---|---|
| A 定理 2(1) 4 点世界恒等式 | P_X=(1/2,1/4,1/8,1/8)，p_S≡3/4，p_t=(1/5,3/10,4/5,3/5)；D={0,1}，θ=3/4，γ=1/5，Reg=2/5 | 按 0–1 风险直算 R_t(a_S*)=13/20、R_t(a_t*)=1/4 → 2/5；=Σ_D P_X|1−2p_t| = 3/10+1/10 ✓ | ✓ |
| A 定理 2(2) 严格负界 / 紧例 | 2γθ=3/10 ≤ 2/5；紧例（3 点世界）Reg=3/10=2γθ 取等 | 3/10 ✓；紧例 3/10 ✓ | ✓ |
| A 定理 2(3) 反例 | a=1/10,b=1/50：Reg=1/25、联合 TV=3/25；ε′=1/100：Reg=1/50、TV=11/100、Reg/TV 1/3→2/11；同 TV 配对（31/50,1/2）Reg=0 | 1/25、3/25 ✓；1/50、11/100、1/3、2/11 ✓；配对 TV=3/25、Reg=0 ✓ | ✓ |
| A 定理 2(5)(N1) | p_S=3/5,p_t=4/5：Reg=0、TV=1/5 | ✓ | ✓ |
| A 定理 2(4) 上界 | TV_joint=33/80；R_t(a_S*)−R_S(a_S*)=2/5≤33/80；R_S(a_S*)=1/4≤R_S(a_t*)=5/8；Reg≤2TV=33/40 | 全部 ✓ | ✓ |
| 02 命 3(b) 证书边际 | ε_B*=11665/16441、λ_cert=9552/11665、M_B 网格 1194/10025、26543/320800、7439/160400、3213/320800、−2113/80200、−6889/40100、−9277/20050 | 7 值逐一 ✓；M_B(λ_cert)=0 ✓；M_B>0⇔ε_B>ε_B* ✓；gap=2902216/991525 ✓；λ∈{1,3/2,2} 上 M_B<0 且 Δ₀>0 ✓ | ✓ |
| PAC-Bayes n=8 | η=(3/8,3/8,1/2,3/8,3/8)、η_max=1/2、states 1287、good 1172、P(E)=834926649313321/838860800000000 | 独立枚举 6 点 (x,y) 状态空间：η 同、1287/1172 同、P(E) 同一分数 | ✓ 逐位 |
| PAC-Bayes n=16 | η=(1/4,5/16,5/16,5/16,1/4)、η_max=5/16、states 20349、good 10538、P(E)=27586973848648819162604947569/28147497671065600000000000000 | 同（20349/10538；P(E) 同一分数；概率和恰 1） | ✓ 逐位 |
| 非对称目标类 | V_mm=17/40，p*=1；G_max/G_min：ε=0 → 0/−3/20；1/4 → 7/64/−83/320；1/2 → 3/16/−27/80 | 独立枚举（2^16 闭式）：同 ✓ | ✓ |
| 饱和 / 噪声 / 多代 | γ=(1,3/2,…,255/128)、Γ_8=1793/128；隔代噪声 Γ_6=−159/8；全噪声 Γ_6=−63；逐代 tau_hist=0 ⇒ Γ₃^max=0 | ✓ | ✓ |
| D4 余量与 α | e<11/4、e⁴=14641/256=57.19<60、c₄>7/5、δ+c₄>19/10>1；α=13/256=0.0508>1/60=0.0167 | ✓（数值上与 07 的 c₄≈1.4308、δ+c₄≈1.9308 自洽） | ✓ |
| 其余 | 94 条全 P；meta.scope 三栏齐；tests 54 项命名齐全 | ✓ | ✓ |

## 4. 变异测试（临时副本，7 个）

| 变异 | 内容 | 结果 | 判读 |
|---|---|---|---|
| **MUT1** | lin_saturation_predicate 恒 True | 2 failed / 52 passed | 被抓 ✓（sat_rho=2 注入 + 谓词 False 断言起作用） |
| **MUT2** | zt_bound_ok 恒 True | 1 failed / 53 passed | 被抓 ✓ |
| **MUT3** | pt_eta_is_valid 恒 True | 1 failed / 53 passed | 被抓 ✓ |
| **MUT4** | pt_certificate_ok 恒 True | **54 passed（全过）** | **未抓** → 见 R2 |
| **MUT5** | n0 行 bound 字段改 64（V1 的 M3 类） | 2 failed / 52 passed | 被抓 ✓（语义断言钉住 bound，而非只靠快照） |
| **MUT6** | t2_regret_identity 去掉 1{D} | 5 failed / 49 passed | 被抓 ✓ |
| **MUT7** | d4 的 α>α/G 翻转 | 5 failed / 49 passed | 被抓 ✓ |

与 V1 对比：V1 下「check 改恒真」35/35 全过；V2 下 MUT1 被抓 → 该缺口补上。V1 下「放大界」只被 JSON 快照抓到；V2 下 MUT5 被语义断言抓到 → 补上。

## 5. 残余问题（3 条，均非阻断）

| # | 位置 | 问题 | 修法 |
|---|---|---|---|
| **R1** | JSON check 91 名称（theorem2_t1_failure.no_margin_counterexample 里 half_abs_diff 字段） | 名称仍写「01 §2.2(3) 的 |p_S-p_t|/2 记为 3/50，差因子 2」；但 01 当前文本（V1.1，line 160 与修订表 A2）用 TV = |p_S−p_t| = a+b，故该括注对 01 的描述已过期，与 05 §6 的「已核对：01 V1.1 取 |p_S−p_t|，与本机检一致」互相矛盾（E 在 V2.1 只改笔记、未重跑 JSON，自述）。数值（Reg=1/25、TV=3/25、detail 的 |pS-pt|=3/25）都对。 | 把名称/括注改为「01 取 TV=|p_S−p_t|=a+b」；half_abs_diff 改名 legacy_half_abs_diff 或删除；重跑并更新 SHA 与 05 §8 指纹；数值不变。 |
| **R2** | tests 头注 L6–7 与 pt_certificate_ok | 头注称 pt_certificate_ok「对坏输入必须为 False」，但 tests 只有两处 is True（L516、L530），无 is False；变异 MUT4 存活 54/54。该谓词 (b0−r_S/ε_B>0)==(ε_B·b0>r_S) 对 ε_B>0 是代数恒等式，正常输入下不可能 False。 | 要么补一条负向断言（如 ε_B≤0 或 b0≤0 时 pt_certificate_ok 为 False），要么头注只列真有 False 断言的三项并注明 pt_certificate_ok 为恒等式谓词。 |
| **R3** | JSON pac_bayes n=8/16 的 stats.*.actual_mean（及 rhat_mean） | 存为 exact: null + approx + exact_omitted_bits（6534 / 24418 位）：与「JSON 全部 Fraction 精确」的口径不完全一致（check 内部仍精确；05 §1 与 §9#4 已说明）。 | 附录若要求 JSON 自含可核：保留 exact（体积大）或在该字段旁注明「由 check 以精确值计算、JSON 省略，位长见 exact_omitted_bits」。 |

次要 nit：05 §8 写 src 2136 行 / tests 1063 行；我以 ReadAllLines 计 2135 / 1062（差 1，属末行/计数口径）；字节数与 SHA 前缀一致，不影响结论。

## 6. 作为论文附录机检还缺什么

- **主体已达标**：可复跑脚本 + 54 项 pytest（含负向断言与注入）+ 确定性 JSON（SHA 可复现）+ 三档强度标注（有限小世界实例 / 自洽玩具 / 未机检，且写入 meta.scope）+ 旧值无回归。
- 若要「零瑕疵」（都不影响结论）：
  1. R1 的字符串（check 91）与 R2 的断言/头注；改 R1 需重跑并更新 05 §8 的字节数/SHA。
  2. 引用版本固定：05/meta 引用了 01 V1.1、02/03 V1 等文本；附录应写明所引笔记的版本号/时间戳或 SHA（01/02/03 仍在修订）。
  3. 「未机检」清单已列（02 引理 2/定理 2/推论 2.1/命题 2.2/命题 4/命题 5；03 定理 1/命题 1.4/Prop 4.2/命题 3(a)(b)/Def 5；A 定理 2 的 Pinsker/KL 紧性）——附录应原样保留，别把「有限小世界实例」写成「定理检验」；A 定理 2 目前只核 TV 版上界，若要用 2L√(KL/2) 需放弃 Fraction-only 或加有理夹逼。
  4. 措辞提醒：check 01–16 名称已注明「G_max = tau/4（世界对称性等式）」；附录表格别再把它写成 Theorem 1 的紧性。

## 7. 未核项

- 我未逐条重跑 94 条 check 的每条分支（重跑整体 + 独立复算 §3 的 21 个新数值 + §1 的旧值回归核对）。
- 本轮未重读 02/03 全文（沿用 07 的核对）；01 只核了 TV 定义与 A1/A2 两条。
- 临时目录 %TEMP%\e_recheck_015441265（重跑）、%TEMP%\e_recheck_mut（变异）与若干 .py 仅用于本次复核，不属交付物。

---

## 附：终审顶点（V2，2026-12-25 02:05；不再追加复审）

- **三条非阻断残余（R1/R2/R3，定义与修法见 §5）**：
  - **R1** — JSON check 91 名称仍写「01 §2.2(3) 的 |p_S-p_t|/2 记为 3/50，差因子 2」，与 01 当前文本（V1.1：TV = |p_S−p_t| = a+b）矛盾（E 只改了 05 笔记未重跑 JSON）。仅字符串过期；数值 Reg=1/25、TV=3/25 正确。修后需重跑并更新 05 §8 的字节数/SHA。
  - **R2** — tests 头注（L6–7）称 pt_certificate_ok「对坏输入必须为 False」，实际只有两处 is True（L516/L530），变异 MUT4（谓词恒真）存活 54/54；该谓词 (b0−r_S/ε_B>0)==(ε_B·b0>r_S) 是代数恒等式，正常输入下不可能 False。
  - **R3** — PAC-Bayes n=8/16 的 Gibbs 均值在 JSON 存为 exact:null + approx + exact_omitted_bits（6534 / 24418 位）；check 内部仍精确、05 §1 与 §9#4 已说明；附录若要求 JSON 自含可核需补注或保留 exact。
- **最终判词：PASS（无阻断）**。R1、R2 交 E 修（文档/测试小项）；R3 保留现状即可（附录注明）。除此之外，94/94、54 passed、JSON SHA 复现、07 §6–§8 全部落实、独立复算 21 个新数值全对、旧值无回归。
- 本文件为 V2 对 E V2 修订的**最终**复核文本，不再追加。
