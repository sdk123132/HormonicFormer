# 41 W10 复审：36 号审稿 M1/M2/M3 与 m1–m12 的落实核验

> 复核 V9（只读），2026-12-25。仅写本文件；01/13/14 与 notes/36 未改。核对对象：notes/34（40492 B，3:25:24）、results/34（44838 B，3:26:14）、src/bregman_check.py（42661 B，3:24:05）、tests/test_bregman_check.py（5497 B，3:22:52）。

## 0. 新判词：PASS

M1/M2/M3 与 m1–m12 均已在 note/JSON/脚本/测试中落实；机器检查可复跑（29/29、10 passed、全量 81 passed）；--torch-repro 可复跑且与记录一致；我用**自写独立 torch 前向**（不调用 W10 的类）复算 3 切片三模型 loss 与 ex4、ex3 关键数，逐位一致。剩余 6 条均为 cosmetic/措辞级、不阻断。

## 1. 我实际重跑与独立复算

- 默认机检：python src\bregman_check.py → exit 0，all_passed=true，n_checks=29，n_failed=0（29/29 PASS，逐项 name 与 JSON 一致）。
- pytest：python -m pytest -q tests\test_bregman_check.py → 10 passed in 1.18s；python -m pytest -q（全量）→ 81 passed in 15.42s。
- 可选复跑：python src\bregman_check.py --torch-repro → exit 0；multislice（std 3.8093/3.7320/3.4279；zero 6.4870/6.2051/6.1254；trained 5.2668/5.3249/4.8572）、alpha/T 扫描（0→1：3.8093→6.4870；T 扫 7.1014/6.4870/6.3573/7.1564/7.9316）、spectrum（lamH_max 10.715、kappa_ub_mean 9.915、W_fro 6.882–12.672）、diagnostics（std H 2.0061 / sd_qk 3.7044 / sd_keypen 8.6595 / mean_pen 21.8179；zero 2.9839/2.4420/7.5841；trained 2.9319/2.3598/17.6132/16.9349/43.8852）、g1_scale_check（q_std 0.1→1.5512，1.0→1.4103，3.0→0.9577）全部与 notes/34 的表和 results/34 的记录一致。
- **独立 torch 前向**（自写，未 import bregman_check）：以 GPT-2 权重 + 路线图 per-head 公式（ψ 维 64、T=8；s3_step_995.pt 逐层 W/b）算 3 切片 loss：
  std [3.8093, 3.7320, 3.4279]（均值 3.6564，PPL 38.72）；
  zero [6.4870, 6.2051, 6.1254]（均值 6.2725，PPL 529.80）；
  trained [5.2668, 5.3249, 4.8572]（均值 5.1496，PPL 172.37）。
  → 与 note §1.3 表、JSON cpu_reproduction.multislice 完全一致。
  （自证记录：我第一版 zero 分支把 |k_j−q_i|² 的轴写反，得 6.8074/7.1360/6.5426；修正轴向即得 6.4870/6.2051/6.1254。差异来自我的实现，不是 W10 的数据——标准与 trained 分支首跑即逐位吻合，可佐证。）
- 独立复算 ex4（Decimal）：F1 得分 1.231059 / 2.462117；F2(c=ψ) 得分 1.731059 / 3.462117；差 0.5 / 1.0 = ⟨∇ψ(0),k⟩（∇ψ(0)=(0.5,0)）。锚定 F2（c_θ=D_ψ(k‖0)）与 F1 之差逐 k 为 0.0。
- 独立复算 ex3（60 位 Decimal）：KL 直接 0.261521964214562，公式同值，差 3E−60（与 note 的 "3×10^−60" 一致）。
- 独立算术：3 切片均值 3.6564/6.2725/5.1496、PPL 38.72/529.80/172.37；切片/pooled 比 45.12/24.36=1.852、193.79/221.93=0.873、656.57/648.66=1.012；Δloss 2.6777/3.2821=0.8159、1.4575/2.2095=0.6597；三切片排序均为 标准<trained<psi_zero。
- 写范围：01 目录最新 mtime 仍是 2026-10-28（未改）；notes/36 仍 26433 B / 3:18:01（未改）；W10 仅动上述 4 文件（+pycache）。

## 2. 逐条落实情况（M1/M2/M3 与 m1–m12）

| 编号 | 落实位置 | 复审结论 |
|---|---|---|
| M1 | note §0.5、§4 F2 节（锚定 c_θ(k)=D_ψ(k‖0)、明确 "c_θ≡ψ 不等于 F1"、Δ̃ 定义与两种锚定写法）、§5 ex4；JSON fixes[F2]（formula/properties/CAUTION/counterexample/residual_bias/P2 重写）；脚本 4 个 F2/F1 checks | **已落实且正确**（我独立复算一致；Δ̃ 在锚定下 = −ψ(0) 为 key-常数，与推导一致） |
| M2 | note §0 第 1 条、§1.2 末句、§3.1 标题+正文、§3.3 末条、§6.5；JSON claims I_attribution/I_scope、mechanisms a/c verdict 与 verdict_tag | **已落实**（grep 无残留 "主因、已证" "最优点本身偏了"）；仅 §3.3 标题 "不是主因（证据反对）"/JSON mechanism c "NOT THE CAUSE" 与降级略不对称，见 R2 |
| M3 | 脚本+测试落盘（纯 stdlib 路径不 import torch、不写文件、确定性 LCG、无 random/time/datetime）；note §1.3 多切片表 + "重建可信度的诚实口径" 段（偏移翻转、1.85×/0.873×/1.012×、81.6%/66.0%、"656.57≈648.66 不能单独当强证据"）；§6.2 重写；JSON cpu_reproduction.multislice + validation_honest、ablation_*/spectrum/diagnostics/g1_scale_check 的 reproducible_from、reproducibility 块、review_response 块 | **已落实**（可复跑已实跑；唯一保留的边界是 torch 读数依赖 HF gpt2 缓存 + torch，属环境约束且已在文内注明） |
| m1 | 定理 2 显式 −Σσ(z_m(q))b_m（只依赖 q）+ 证明；单侧支配改为 "s_ψ+Σσ(z_q)b ≤ s₀"；脚本 T2_decomposition_with_qonly_b_residual（误差 1E−58）、T2_one_sided_dominance_mod_qonly、T2_b0_pointwise；测试 test_t2_lower_bound_and_b_residual_direct 用 Decimal 独立核对 | 已落实 |
| m2 | 命题 8 改为 "λ_min≥1（取等 ⟺ 存在与 W 所有行正交的方向，rank W<d；满列秩时严格 >1）"；注明 κ 是上界；JSON P8 与 spectrum 字段改 kappa_ub_*；脚本由 eigvalsh 得 lmin（报 1.0，λ_min≈1.000） | 已落实（R6 小措辞） |
| m3 | 命题 7 常数 1/8 + 证明（σ'≤¼、∫₀¹|1−2t|dt=½）；脚本 P7 max ratio 0.0976 ≤ 1；测试断言 | 已落实 |
| m4 | §2.3 表拆成两行：mean_j(½‖k_j‖²)/T = 21.82/18.86/16.93 与 mean R_ψ/T（因果对）= 0/18.21/43.89，并写明口径不同；JSON diagnostics 两组值齐备 | 已落实 |
| m5 | §1.1 与 §6.4 改为 "逐层 0.1984…0.9732（layer 11 最小、layer 6 最大）"；测试 test_p01... 断言 min_layer==11、max_layer==6 | 已落实 |
| m6 | §3.3 首 10 步均值 6.4633；§1.3 "α=0.1 已是 1.65×（74.31/45.12）"；脚本 p01_s3_train_dynamics 复核 6.46325 | 已落实 |
| m7 | §2.3 "标准 GPT-2（自身激活）" 列：H 2.006、sd_qk 3.704、sd_keypen 8.660、mean_pen 21.82（--torch-repro 输出 2.0061/3.7044/8.6595/21.8179），并注明与 psi_zero 的 2.984/2.442 不同、旧版误复用 | 已落实 |
| m8 | F1/F2 的 P1 改称 "实现自检/单元测试，非可证伪预测"；机制证伪归 P2/P3；JSON predictions 同步 | 已落实 |
| m9 | §6.4 改为 q∼N(0,0.1²)（明确与 train.py 的 torch.randn(16,dim)*0.1 同尺度）→1.55；N(0,I)→1.41；N(0,3²)→0.96；并写明 G1 规格是 100 个 val batch 的平均激活 h̄、不可由快照精确复算；JSON g1_scale_check 三尺度 | 已落实（R5 小措辞） |
| m10 | §3.3 注明 995 是落盘 checkpoint（"Batch 984->995 complete"）、step 999 loss=5.2573 来自随后一 batch 未落盘；val PPL step 500=234.8301 来自 report/s3_train_log.txt（s3_results 的 val_ppls 为空） | 已落实 |
| m11 | §2.2 改为 "真正约束是单侧支配 + 形状刚性，而不是 177.4 nats 的预算"；JSON T2 同步 | 已落实 |
| m12 | §2.2 推论改为 "任何成员的缺口 q·k−s_ψ（模 q-only 项）≥ ½‖k‖²…本族任何成员都达不到 q·k+行常数"；二次成员是唯一使双线性部分匹配的候选；JSON T4 同步 | 已落实 |

## 3. 剩余问题（均不阻断）

- R1（minor，数字口径）note:51 "trained 的 loss（5.27–5.32）与 01 日志末步训练 loss（step 999=5.2573）同量级"——三切片 trained loss 为 5.2668 / 5.3249 / 4.8572，范围应为 4.86–5.32（或注明仅 rows [0,1]/[100,101] 为 5.27–5.32）。不影响 "同量级" 结论。
- R2（minor，框架对称性）§3.3 标题 "（c）优化病态 / 条件数 / 温度耦合 —— 不是主因（证据反对）" 与 JSON mechanisms.c "NOT THE CAUSE"，与 M2 的 [Interpretation] 降级略不对称：现有证据排除的是数值病态（grad≤0.478<clip、无 NaN、条件数有界），并未分离 "优化不充分"。建议改为 "未观察到优化病态；优化对 trained 差距的贡献未分离"。
- R3（cosmetic）note:2 仍写 "50 位 Decimal"、§5 标题仍写 "Decimal(50)"，而脚本 prec=60、ex3 正文已写 "Decimal 60 位下"——统一为 60。
- R4（cosmetic）§1.3 "Δloss 2.678 / 1.458 nats，捕获 81.6% / 66.0%" 是单切片 [0,1] 口径（3 切片口径为 2.6161 / 1.4932 → 79.7% / 67.6%）；加 "单切片" 二字更精确。
- R5（cosmetic）JSON g1_spec_note 仍保留修订口气 "G1 reported per-layer 0.3526..0.9732? corrected: ..."；可清成一句陈述。
- R6（cosmetic）note §2.2 写 "条件数…该值以 λ_min=1 计"，而脚本实际由 eigvalsh 算 λmax/λmin（laminH_min 报 1.0 是因 λ_min≈1.000，四舍五入）；数值等价且是保守上界，措辞可改 "λ_min≈1.000（实测），κ≈λ_max"。

无阻断问题。以上 6 条不改变任何结论、数值或可复现性。

## 4. 对外可引 2 条（修订后版本）

1. **定理 3 + ex1 + 3 切片复现 + α 消融**：ψ=½‖·‖² 的 Bregman 注意力不等于标准点积注意力——−D_ψ0(k‖q)/T=(q·k−½‖k‖²)/T−½‖q‖²/T，行 softmax 与 q·k/T 等价**当且仅当该行可见 key 的 ‖k_j‖² 为常数**（ex1：q=(2,0)，k=(2,0),(3,0),(0,0)，T=2：标准 argmax=k₂、Bregman argmax=k₁，softmax (0.2595,0.7054,0.0351) vs (0.4658,0.3628,0.1714)，Fraction/Decimal 可逐位复算）。经验上：3 切片均值 loss 标准 3.6564 / psi_zero 6.2725 / trained 5.1496；冻结 GPT-2 的 α 扫描 PPL 45.1→656.6 把 key 范数惩罚因果隔离。可复跑：python src/bregman_check.py（纯 stdlib，29 checks）与 --torch-repro。
2. **定理 1+2+5(+4) 的结构表述 + F1/F2 的锚定原则**：Bregman 注意力是 "key 先验 e^{−ψ(k)/T} 与特征映射 ∇ψ 被同一 ψ 绑死" 的指数族；对 ψ=½‖x‖²+Σsoftplus，s_ψ ≡ q·k−½‖k‖²−Σ_m h_m（模 q-only 项），R_ψ≥½‖k‖²、s_ψ≤s₀，KL(p*‖p_ψ)=E_{p*}[R]/T+log E_{p*}[e^{−R/T}]≥0，且**不存在可微 ψ 精确表示 q·k/T**（定理 4）。因此 "零曲率 ⇒ 标准注意力" 是错前提；最小修正是参考锚定 s^{F1}(q,k)=−[D_ψ(k‖q)−D_ψ(k‖0)]/T（二次 ψ 精确退化为 q·k/T）；若保留 key 侧几何，F2 必须锚定 c_θ(k)=D_ψ(k‖0) 才 ≡F1，**c_θ=ψ 不等价于 F1**（ex4：F1 1.231059/2.462117 vs F2(c=ψ) 1.731059/3.462117，差 ⟨∇ψ(0),k⟩；Δ̃(k)=c_θ(k)−D_ψ(k‖0)−ψ(0)）。

## 5. 复审边界

- 已重跑：默认机检（29/29）、pytest（10 passed）、全量 pytest（81 passed）、--torch-repro（全块一致）；并以自写独立 torch 前向核对 std/zero/trained 三切片共 9 个 loss，独立 Decimal 核对 ex4、ex3。
- 未逐位重算：α/T 扫描逐点、逐层谱、逐层诊断、G1 三尺度（由 --torch-repro 复跑一致 + 36 号已核其内部自洽覆盖）。
- F1/F2 重训未做（仍是待检验预测，非本轮范围）；未改 01/13/14 与 notes/36；唯一写入本文件。
