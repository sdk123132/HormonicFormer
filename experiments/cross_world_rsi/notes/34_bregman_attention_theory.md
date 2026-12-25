# 34 Bregman 注意力：数学失效条件、可行条件与 G2 复盘

> 研究组 W10，第五轮，2026-12-25。只读分析项目 01_新框架；不联网、不 git、不 GPU；数值校验用纯 stdlib（Fraction + 50 位 Decimal）与 CPU 只读前向。机器可读结果见 results/34_bregman_attention_theory.json。
> 记号：项目里的实现写成「D_ψ(k‖q)，key 在第一位、query 在第二位」，与路线图 §0 的 α_ij = softmax_j(−D_ψ(k_j‖q_i)/T) 一致；本文沿用。

## 0. 核心结论（3–5 行）

1. **psi_zero 的失败已由冻结 GPT-2 上的 α 消融因果定位为 key 范数惩罚；trained（221.93）的 9.1× 差距与同一结构偏置一致（[Interpretation]），但未与优化/容量分离。** 在实现族 ψ(x)=½‖x‖²+Σ_{m=1}^{256} softplus(w_mᵀx+b_m) 下，logits 精确化成 s_ψ(q,k)=⟨∇ψ(q),k⟩−ψ(k) = q·k−½‖k‖²−Σ_m h_m(q,k)−Σ_mσ(z_m(q))b_m（最后一项只依赖 q，softmax 无关；定理 2），其中 h_m≥0。所以「二次 ψ」（psi_zero）注定是**点积注意力减去 key 范数惩罚**，不是点积注意力；在真实 GPT-2 激活上该惩罚的跨 key 标准差约 7.6 nats、均值约 18.9 nats，远大于 q·k/T 的 2.4 nats，把 psi_zero 自身激活上的行熵从 2.98（其 p*_own）压到 1.07（KL 10.35 nats）。α 消融只对 psi_zero 做因果隔离；trained 是否仍由结构错配主导，须由 F1/F2 重训（P2）判定。
2. **题面「ψ=½‖·‖² 时与 q·k 等价」不成立。** −½‖q‖² 确实是行常数、会被 softmax 吸收，但 −½‖k_j‖² 依赖 key，不会被吸收；精确等价条件是**每行可见 key 的 ‖k_j‖² 恒定**（定理 3）。而且路线图 §1.2/§2.4 与 G0 测试本身写的就是带惩罚的 baseline softmax(QKᵀ/√d − ‖K‖²/(2√d))。更进一步：**没有任何可微 ψ 能精确表示标准注意力 q·k/T**（定理 4）。
3. **经验复现（CPU 只读、同一 512-token 切片）**：标准 GPT-2 loss 3.809 / psi_zero 6.487（PPL 656.6，逼近报告值 648.66）/ trained（s3_step_995.pt）5.267（PPL 193.8，对应 pooled 221.93）。冻结 GPT-2 上把 logits 改成 (q·k−α·½‖k‖²)/T 后，α=0,0.1,0.25,0.5,0.75,1 的 PPL 单调为 45.1→74.3→187.6→396.5→542.9→656.6，**key 范数惩罚被因果隔离**。
4. **trained 相对 psi_zero 是真实改进（1.22 nats），但没有回到标准注意力**：trained 的惩罚相关系数从 1.0 降到 0.71、惩罚分布更宽（sd 17.6 nats），其注意力相对自身点积注意力的 KL 仍为 10.61 nats、熵 1.03。BLOCKED_G2 里的「梯度爆炸 / bf16 未启用」猜测不被数据支持：grad_norm 最大 0.478（clip=1.0 从未触发）、无 NaN、Hessian 条件数仅 5–17，损失平稳下降 6.42→5.26。
5. **可证伪修正（2 条）**：F1「参考锚定 Bregman 分数」−[D_ψ(k‖q)−D_ψ(k‖0)]/T = ⟨∇ψ(q)−∇ψ(0),k⟩/T（二次 ψ 精确退化为标准注意力）；F2「解耦 key 势」−D_ψ(k‖q)+c_θ(k)，锚定 c_θ(k)=D_ψ(k‖0)（于是 F2≡F1；注意 c_θ=ψ 并不等于 F1，见 §4 反例）。仅调温度或换对称 Jeffreys 散度都修不了（命题 6 与 §4）。尚未跑修复后的重训。

---

## 1. 证据基线、实现事实与一处题面前提更正

### 1.1 G2 读数与运行版本（只读核对）

| 项 | 值 / 事实 | 来源 |
|---|---|---|
| ppl_test_psi_zero | 648.6601 | report/BLOCKED_G2.md、checkpoints/k2_k3_k4_results.json |
| ppl_test_bregman_trained | 221.9285 | 同上 |
| ppl_test_gpt2_frozen | 24.3569 | 同上 |
| 比值 | 9.112（判据 ≤1.01） | BLOCKED_G2.md |
| G1 Hessian 偏差 | 均值 0.579（逐层 0.1984…0.9732；最小 layer 11、最大 layer 6），PASS | checkpoints/k2_k5_results.json |
| G2 所用 ψ 形状 | (256, 64)，12 层各一个 | checkpoints/s3_step_995.pt、bregman_gpt2_quick.pt |

**判定 G2 跑的是 per-head 版**：checkpoint 的 psi.W 是 (256, 64)，与路线图 §2.3「一个 ψ per layer, head_dim=64 维，12 个头共享」一致；T=√64=8，可训练参数 12×(256×64+256)=199,680（与 train.py 的 expected=199_680 吻合）。

**一个必须登记的时间线问题**：当前 bregman_attn/attention.py 的 mtime 是 2026-06-30 **18:42:18**，晚于 BLOCKED_G2.md（18:26:20）和 k2_k5_results.json（18:26:00）。当前 attention.py 已改成「整维单头」：psi = ConvexPotential(dim=768)、T=√768、dist 形状 [B,S,S]，docstring 写「single-head … matching the user's request for per-layer ψ」。同时 tests/test_attention_baseline.py 仍是多头版（H=4,d_h=16、hand_baseline 带 −‖K‖²/(2√d)）。**结论**：G2 读数来自改造前的 per-head 64 维版（checkpoint 形状 + 逐样本复现双重证实）；在当前 attention.py 下重跑是另一个模型，既加载不了 64 维 ψ 权重，G0 测试也无法匹配。本笔记的理论对两版都成立，只是 d、T、是否分头不同。

### 1.2 题面前提更正（重要）

题面写「ψ(x)=½‖x‖² 时 D_ψ(k‖q)=½‖k−q‖² → −D=q·k−½‖q‖²−½‖k‖²，对每行 softmax 与 q·k 等价——请证明该精确等价」。**这一步是错的**：行常数只有 −½‖q‖²/T，而 −½‖k_j‖²/T 随 j 变化，softmax 不会吸收它。精确写法是

$$-\frac{D_{\psi_0}(k\|q)}{T}=\frac{q\cdot k-\tfrac12\|k\|^2}{T}-\frac{\|q\|^2}{2T},\qquad \psi_0(x)=\tfrac12\|x\|^2 .$$

它与 softmax_j(q·k_j/T) 相等，当且仅当该行所有可见 key 的 ‖k_j‖² 相等（证明见定理 3）。这不是本项目实现偏离路线图：路线图 §1.2 明确写了「Bregman attention 也不等于标准 attention，这不是 bug」，§2.4 的 G0 测试比较的正是 softmax(QKᵀ/√d − ‖K‖²/(2√d))，tests/test_attention_baseline.py 的 hand_baseline 也带 −0.5 k_sq。**真正被忽略的是这个「不是 bug」的设计选择恰好是 psi_zero 崩塌的直接原因（trained 是否也主要由此驱动，见 §3.1 的 [Interpretation]）**；G0 只验证了「实现 = 带惩罚 baseline」，从未验证「带惩罚 baseline ≈ 标准注意力」。

### 1.3 复现与因果消融（CPU 只读，非 01 代码）

用只读 checkpoint 在内存里按路线图重建 per-head Bregman 注意力（T=8，逐层加载 s3_step_995.pt 的 ψ；标准模型为同权重未替换）。单切片（rows [0,1]，2×256=512 tokens）三模型 loss/PPL 及多切片复核（rows [0,1]/[100,101]/[200,201]，各 2×256 tokens；可复跑：python src/bregman_check.py --torch-repro）：

| 模型 | rows 0,1 loss / PPL | rows 100,101 | rows 200,201 | 3 切片均值 loss / PPL | 报告 pooled test PPL |
|---|---|---|---|---|---|
| 标准 GPT-2（点积注意力） | 3.8093 / 45.12 | 3.7320 / 41.76 | 3.4279 / 30.81 | 3.6564 / 38.72 | 24.36 |
| psi_zero（ψ=ψ₀） | 6.4870 / 656.57 | 6.2051 / 495.29 | 6.1254 / 457.31 | 6.2725 / 529.80 | **648.66** |
| trained（s3_step_995） | 5.2668 / 193.79 | 5.3249 / 205.39 | 4.8572 / 128.66 | 5.1496 / 172.37 | **221.93** |

**重建可信度的诚实口径**：切片绝对值与 pooled 不可直接比，且偏移方向在标准与 trained 之间翻转——标准单切片 PPL 是 pooled 的 1.85×（更难），trained 单切片是 pooled 的 0.873×（更易）；单切片 psi_zero 656.57 与 pooled 648.66 只差 1.2%，但同一套重建把标准模型做到 38.72（3 切片均值）vs pooled 24.36（1.59×），故「656.57≈648.66」不能单独当强证据。更稳的相容性证据是**相对差值**：切片相对标准的 Δloss 为 2.678 nats（psi_zero）/1.458 nats（trained），对照 pooled 对数差 ln(648.66/24.36)=3.282 / ln(221.93/24.36)=2.210 nats，分别捕获 81.6% / 66.0%；且三个切片上排序一致（每个切片都是 标准 < trained < psi_zero）；trained 的 loss（5.27–5.32）与 01 日志末步训练 loss（step 999=5.2573；落盘 checkpoint 为 step 995）同量级。**但重建不是 01 代码本身**：它是按路线图 per-head 版（ψ 维 64、T=8）写的独立实现在 CPU 只读前向；torch 读数可复跑入口为 src/bregman_check.py --torch-repro（可选，需 torch + 本地 HF gpt2 缓存），默认机检与 pytest 纯 stdlib、不依赖 torch。再做**冻结 GPT-2 上的因果消融**（同一 rows [0,1] 切片，把每层 logits 换成 (q·k_j−α·½‖k_j‖²)/T）：

| α（key 范数惩罚系数） | 0 | 0.1 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|---|
| loss | 3.8093 | 4.3083 | 5.2343 | 5.9827 | 6.2969 | 6.4870 |
| PPL | 45.12 | 74.31 | 187.60 | 396.53 | 542.88 | 656.57 |

**α=0 就是标准点积注意力**；α 从 0 到 1 单调把 PPL 推高 14.55 倍，且 α=0.1 已是 1.65×（74.31/45.12）。这就把「psi_zero 的 648 来自 −½‖k‖² 惩罚」做成了控制变量实验。温度扫描（α=1，T=4,8,16,32,64）给出 PPL 1213.6、656.6、**576.7**、1282.2、2783.9：最佳 T=16 仍灾难性，且见命题 6（比值对 T 不变）。两扫描均已通过 src/bregman_check.py --torch-repro 复跑核对（见结果 JSON 的 reproducible_from 字段）。

---

## 2. 形式化与精确命题

### 2.1 参数化

$$\psi(x)=\tfrac12\|x\|^2+\sum_{m=1}^{M}\mathrm{softplus}(w_m^\top x+b_m),\qquad z_m(x):=w_m^\top x+b_m,\quad M=256,\ d=64 .$$

$$\nabla\psi(x)=x+\sum_m \sigma(z_m(x))\,w_m,\qquad \nabla^2\psi(x)=I+\sum_m \sigma'(z_m(x))\,w_m w_m^\top\succeq I .$$

其中 σ(z)=(1+e^{−z})^{−1}、σ'=σ(1−σ)∈(0,¼]、softplus(z)=log(1+e^z)。ψ 严格凸、C^∞，Hessian 特征值 ≥1；无需任何额外单调/归一化约束（这一点排除了「缺归一化导致训练方向错误」的说法）。

注意力权重：p_ψ(j|i)=softmax_j(−D_ψ(k_j‖q_i)/T)，D_ψ(x‖y)=ψ(x)−ψ(y)−⟨∇ψ(y),x−y⟩；因果掩码把 j>i 的 logits 设为 −∞。

### 2.2 精确结构

**[Theorem 1]（打分约化）** 对任意可微 ψ 与 T>0，

$$-\frac{D_\psi(k\|q)}{T}=\frac{\langle\nabla\psi(q),k\rangle-\psi(k)}{T}+\frac{\psi(q)-\langle\nabla\psi(q),q\rangle}{T}.$$

第二项只依赖 q（行常数），故 softmax_j(−D_ψ(k_j‖q_i)/T)=softmax_j((⟨∇ψ(q_i),k_j⟩−ψ(k_j))/T)。
*证明*：代入定义、按 k 展开，对 k 的依赖只剩 ⟨∇ψ(q),k⟩−ψ(k)，其余是 q 的函数。∎

**解读**：Bregman 注意力 =「query 特征 ∇ψ(q) 与 key 做双线性内积」减去「key 势 ψ(k)」。这正是指数族/Gibbs 核的形式 p(j|i)∝e^{−ψ(k_j)/T} e^{⟨∇ψ(q_i),k_j⟩/T}：**key 先验 e^{−ψ(k)/T} 与特征映射 ∇ψ 被同一个 ψ 绑死**。标准注意力没有 key 先验。

**[Theorem 2]（非负惩罚分解；本族的核心恒等式）** 对上述 softplus 族，在去掉只依赖 q 的项后，

$$s_\psi(q,k):=\langle\nabla\psi(q),k\rangle-\psi(k)=q\cdot k-\tfrac12\|k\|^2-\sum_{m=1}^{M}h_m(q,k)-\underbrace{\sum_{m=1}^{M}\sigma(z_m(q))\,b_m}_{\text{只依赖 }q\text{（行常数）}},$$

$$h_m(q,k):=\mathrm{softplus}(z_m(k))-\sigma(z_m(q))\,z_m(k),\qquad 0<\log\!\bigl(1+e^{-|z_m(k)|}\bigr)\le h_m(q,k)\le \log 2+|z_m(k)| .$$

（b_m≠0 时最后一项只依赖 q、对 softmax 无影响；b_m=0 时它消失。下文「≡」均指模仅依赖 q 的项。）
因此若记 R_ψ(q,k):=½‖k‖²+Σ_m h_m(q,k)，则：(i) R_ψ(q,k)≥½‖k‖² 对一切 q,k 成立；(ii) 记二次/W=0 的分数 s₀(q,k)=q·k−½‖k‖²：去掉仅依赖 q 的项 −Σ_mσ(z_m(q))b_m 后，有逐点**单侧支配** s_ψ(q,k)+Σ_mσ(z_m(q))b_m≤s₀(q,k)（b=0 时即 s_ψ≤s₀），且「补偿」只能通过 Σ_m h_m 进行；(iii) 等价地 s_ψ≡s₀+Σ_m φ_m，其中 φ_m:=log2−h_m=log(2σ(z_m(k)))−σ(−z_m(q))z_m(k)≤log2，即每个单元对任意 (q,k) 的正向补偿上限是 log2≈0.693 nats（全层上限 256·log2=177.4 nats，仅在 z_m(q),z_m(k)→+∞ ∀m 的极限逼近）。
*证明*：由 ∇ψ(q)·k=q·k+Σ_mσ(z_m(q))(w_m·k) 与 w_m·k=z_m(k)−b_m、ψ(k)=½‖k‖²+Σ_m softplus(z_m(k)) 直接整理，得 −Σ_mσ(z_m(q))b_m 这一只依赖 q 的残差（b=0 时为 0）。下界：若 z_k≥0，h_m=softplus(z_k)−σ(z_q)z_k ≥ softplus(z_k)−z_k=log(1+e^{−z_k})；若 z_k<0，h_m≥softplus(z_k)=log(1+e^{−|z_k|})。上界：z_k≥0 时 h_m≤softplus(z_k)≤log2+z_k；z_k<0 时 h_m≤softplus(z_k)+|z_k|≤log2+|z_k|。∎

**这条定理回答「为什么 ψ 只能把注意力改坏/改偏」**：
- 任何训练后的 ψ 的 logits 都是「二次基线 s₀」**逐点向下**再减一个非负惩罚；它永远不能把某个 (q,k) 对提到 s₀ 之上，只能把某些对压得更低。
- 但 softmax 只看行内相对差。h_m 的形状使「小投影 key（z_m(k)≈0，h_m≈log2）→ 大正值投影 key（z_m(k)≫0 且 z_m(q)≫0，h_m→0）」获得最多约 log2/单元的**相对**减免。于是训练可以**部分对冲** −½‖k‖²（把被范数惩罚压死的小 key 再压下去），这解释了 648→222 的真实改进；但真正约束是**单侧支配 + 形状刚性**，而不是 177.4 nats 的预算（该预算远大于 ½‖k‖² 的均值 18.9 / sd 7.6 nats）：R_ψ 由 256 个秩一软阈值单元组成、经 σ(z_m(q)) 变成查询相关，训练只能以这种受限形状改写惩罚；实测 R 的跨 key sd 反而从 7.58 升到 17.61 nats（§2.3）。每加一个单元还抬高曲率下界（命题 8）。

**[Theorem 3]（二次 ψ 与标准注意力的精确关系）** 取 ψ₀=½‖·‖²，则 D_{ψ₀}(k‖q)=½‖k−q‖²，

$$-\frac{D_{\psi_0}(k\|q)}{T}=\frac{q\cdot k-\tfrac12\|k\|^2}{T}-\frac{\|q\|^2}{2T}.$$

对某一行 i（可见 key 集 S_i={1,…,i}），softmax_j(−D_{ψ₀}(k_j‖q_i)/T)=softmax_j(q_i·k_j/T) 当且仅当 ½‖k_j‖² 在 j∈S_i 上为常数。
*证明*：两 logits 之差 = −(½‖k_j‖²−½‖q_i‖²)/T；softmax(a)=softmax(b) 当且仅当 a−b 为行常数。∎

**反例（N=3,d=2，精确有理数，见 §5）**：q=(2,0)，k₁=(2,0)、k₂=(3,0)、k₃=(0,0)，T=2。标准 logits (2,3,0) → argmax 是 k₂；二次 Bregman logits (0,−¼,−1) → argmax 是 k₁。softmax 分别为 (0.2595,0.7054,0.0351) 与 (0.4658,0.3628,0.1714)，明显不等。等式 (−D/T)=(q·k−½‖k‖²)/T−½ 逐项精确成立（相差行常数 1）。

**[Theorem 4]（标准注意力的不可表示性）** 设 ψ:R^d→R 可微、d≥1、T>0。不存在 ψ 使得对一切 q 与一切有限 key 集 {k_j} 都有 softmax_j((⟨∇ψ(q),k_j⟩−ψ(k_j))/T)=softmax_j(q·k_j/T)。
*证明*：对任意有限 key 集的 softmax 相等 ⇒ 存在只依赖 q 的 c(q) 使 ⟨∇ψ(q),k⟩−ψ(k)=q·k/T+c(q) 对一切 k 成立。对 k 求梯度：∇ψ(q)−∇ψ(k)=q/T。先取 q=0：∇ψ(k)=−∇ψ(0) 为常向量；再代回得 0=q/T 对一切 q，矛盾。∎

**推论**：由定理 2，任何成员的缺口 q·k−s_ψ（模 q-only 项）≥ ½‖k‖²，且该缺口在行内为常数仅当 ‖k_j‖² 行内为常数；因此**本族任何成员都达不到 q·k+行常数**。在二次子族 ψ(x)=½xᵀAx（A≻0）中，s=qᵀAk−½kᵀAk；要让双线性部分等于 q·k/T 只能取 A=I/T（二次成员是唯一使双线性部分匹配的候选），此时仍留下不可消除的 −‖k‖²/(2T) 缺口。∇²ψ→0（仿射 ψ）时 D_ψ≡0、注意力退化为均匀注意力，也无法恢复。这解释了「G2 在冻结 backbone + 只训 ψ + 该族的协议下不可达 ≤1.01×」的结构一侧（psi_zero 已由 α 消融证实；trained 为 [Interpretation]）。

**[Theorem 5]（行扭曲恒等式 / key 先验倾斜）** 记 p_i*=softmax_j(q_i·k_j/T) 为标准注意力行，p_{ψ,i} 为 Bregman 注意力行，R_ψ 如定理 2（可相差任意行常数）。则

$$p_{\psi,i}(j)=\frac{p_i^*(j)\,e^{-R_\psi(q_i,k_j)/T}}{\mathbb E_{p_i^*}\!\bigl[e^{-R_\psi(q_i,\cdot)/T}\bigr]},\qquad \mathrm{KL}(p_i^*\|p_{\psi,i})=\frac{\mathbb E_{p_i^*}[R_\psi]}{T}+\log\mathbb E_{p_i^*}\!\bigl[e^{-R_\psi/T}\bigr]\ \ge 0,$$

且 KL=0 当且仅当 R_ψ(q_i,·) 在行支撑上为常数；该式对 R_ψ↦R_ψ+c(i) 不变。
*证明*：p_{ψ,i}(j)∝e^{q_i·k_j/T}e^{−R_ψ/T}=p_i*(j)Z_i*e^{−R_ψ/T}，归一化得倾斜式；KL=E_{p*}[−log(p_ψ/p*)]=E_{p*}[R_ψ/T]+log E_{p*}[e^{−R_ψ/T}]；由 Jensen 非负；取等条件由倾斜式即得。∎

**二阶展开**（当 R_ψ/T 波动小时）：KL ≈ Var_{p_i*}(R_ψ)/(2T²)。这一式把「注意力被扭曲多少」化为「惩罚在 p_i* 下波动多少」，是无需重训、对任意 ψ 都可直接算的诊断量。注意行常数不影响它，**mean 大本身无害，sd 大才有害**；但 R_ψ 的结构决定了 sd 下界（定理 2、命题 8）。

**[Proposition 6]（key 范数偏置的尺度不变性）** 设 key k∼N(0,v_k I_d)、query q∼N(0,v_q I_d) 独立，T=√d。则

$$\mathrm{sd}_k(q\cdot k/T)=\sqrt{v_qv_k},\qquad \mathrm{sd}_k\bigl(\tfrac12\|k\|^2/T\bigr)=\frac{v_k}{\sqrt2},\qquad \frac{\mathrm{sd}(\text{key 惩罚})}{\mathrm{sd}(\text{信号})}=\sqrt{\frac{v_k}{v_q}}\cdot\frac1{\sqrt2},$$

与 d 无关；当 v_q=v_k 时比值恒为 1/√2≈0.707。均值 E[½‖k‖²/T]=½√d·v_k，均值/信号 sd=½√d·√(v_k/v_q)。**更一般地：对任意 key 分布与任意固定 T，q·k/T 与 ½‖k‖²/T 同乘 1/T，所有全局 logit 缩放（温度、行标准化）都不改变二者的相对量级。**
*证明*：‖k‖²=v_kχ²_d，Var=2d v_k²，故 sd(½‖k‖²/T)=½√(2d)v_k/√d=v_k/√2；q·k 条件于 q 的方差=v_k‖q‖²，E‖q‖²=dv_q，故 sd=√(d v_q v_k)/√d=√(v_qv_k)。（sd_k 记对 k 的（退火）联合标准差；给定 q 时条件 sd=√v_k‖q‖，d 大时集中于 √(v_qv_k)。）∎

**实测（psi_zero 模型自身激活，2×256 tokens；标准 GPT-2 自身激活同口径见 §2.3）**：逐层跨 key 平均，sd(q·k/T) 均值 2.44（范围 0.85–5.20），sd(½‖k‖²/T) 均值 7.58（1.88–23.25），比值均值约 2.7（1.7–4.5）；key 惩罚均值 18.9 nats（4.4–56.7）。真实 key 非各向同性且各头尺度差异大，所以比高斯模型更糟。注意这些均值本身可被行归一化吸收；**有害的是 7.58 nats 的跨 key 波动**。

**[Proposition 7]（不对称性：有界、且不是独立病根）** 对任意 C² 严格凸 ψ，

$$D_\psi(k\|q)-D_\psi(q\|k)=\int_0^1(1-2t)\,(k-q)^\top\nabla^2\psi\bigl(q+t(k-q)\bigr)(k-q)\,dt .$$

对本族，∇²ψ=I+Σ_m σ'(z_m)w_mw_mᵀ，故

$$D_\psi(k\|q)-D_\psi(q\|k)=\sum_m\bigl(w_m^\top(k-q)\bigr)^2\int_0^1(1-2t)\,\sigma'\bigl(z_m(q+t(k-q))\bigr)\,dt,\qquad \bigl|D_\psi(k\|q)-D_\psi(q\|k)\bigr|\le\tfrac18\,(k-q)^\top W^\top W(k-q).$$

*证明*：D_ψ(k‖q)=∫₀¹(1−t)(k−q)ᵀH(q+t(k−q))(k−q)dt；把 D_ψ(q‖k) 换元 t↦1−t 得 ∫₀¹ t(⋯)dt；相减即得。上界：|1−2t|≤1、σ'≤¼、∫₀¹|1−2t|dt=½ ⇒ 常数 ¼·½=1/8（V9 实测 max|diff|/quad=0.038≤1/8；本脚本采样 max|diff|/(quad/8)=0.098≤1）。∎

**判定**：对称化（Jeffreys）也不能消除 key 先验——二次 ψ 本来就对称，½[D(k‖q)+D(q‖k)]=½‖k−q‖²，惩罚 −½‖k‖² 原封不动。因此任务提到的「(b) 不对称/三角不等式破坏」**不是** G2 的独立机制：真正的方向性效应来自 §2.2 的 key 势 −ψ(k)（倾斜公式），它在对称的二次 ψ 下就存在。toy 反例（§5 ex2）：ψ=½‖x‖²+softplus(x₁)，q=(0,0),k=(1,0) 时 D(k‖q)=0.62011、D(q‖k)=0.61094（差 0.00917，量级温和小）。[Conjecture C9] 在因果设置中 key 势是施加在所有未来 query 上的 query-无关先验，若 ‖k_j‖ 与位置/词频相关则成为系统性位置/词偏置；本轮未测位置相关性，实测 corr(R,½‖k‖²)=1.0（psi_zero）与 0.71（trained），说明惩罚仍以 key 范数为主。

**[Proposition 8]（曲率与条件数）** 对本族：H(x)=∇²ψ(x)=I+Σ_mσ'(z_m(x))w_mw_mᵀ，λ_min(H)≥1（取等 ⟺ 存在与 W 所有行正交的方向，即 rank(W)<d；本族 M=256>d=64、W 满列秩时 λ_min>1 严格），λ_max(H(x))≤1+¼λ_max(WᵀW) 对一切 x；κ(H)≤1+¼‖W‖_F²。∇ψ 是**扩张**映射：⟨∇ψ(x)−∇ψ(y),x−y⟩≥‖x−y‖²。R_ψ(q,·) 关于 k 是 **1-强凸**（∇_k²R_ψ=H(k)⪰I）。
**实测 trained ψ（s3_step_995，q∼N(0,I₆₄) 512 样本）**：‖W‖_F∈[6.88,12.67]（12 层），行范数中位数 0.41–0.78、最大 1.09（初始化约 0.01√64=0.08，涨 5–14 倍）；λ_max(H) 均值 10.7（逐层 5.07–17.24，与上界 1+¼λ_max(WᵀW) 吻合）；条件数均值 9.9（最大 17.2）——该值以 λ_min=1 计，是真实 κ 的**上界**（λ_max 型上界；λ_min>1 时真 κ 更小）；tr(H)−d 均值 23.3（11–35）。**几何确实非平凡（G1 PASS 合理），但条件数有界，不存在 Hessian 爆炸。**

### 2.3 为什么 trained 改进了 1.22 nats 却离标准更「远」：自身激活上的诊断

在三模型各自的前向激活上（per-head、T=8、rows [0,1] 2×256 tokens；标准模型用 c_attn forward hook 取自身激活），逐层计算 p*_own=softmax(q·k/T) 与 p_ψ 的行 KL、熵、R_ψ 的跨 key sd（均值，12 层平均；可复跑：src/bregman_check.py --torch-repro 的 diagnostics）：

| 指标（12 层均值） | 标准 GPT-2（自身激活） | psi_zero（自身激活） | trained（s3_step_995，自身激活） |
|---|---|---|---|
| 切片 loss / PPL | 3.8093 / 45.12 | 6.4870 / 656.57 | 5.2668 / 193.79 |
| KL(p*_own‖p_ψ)，nats | 0 | **10.35** | **10.61** |
| 行熵 H(p*_own) → H(p_ψ) | 2.006 → 2.006 | 2.984 → **1.072** | 2.932 → **1.034** |
| sd_j(q·k/T) | 3.704 | 2.442 | 2.360 |
| sd_j(½‖k‖²/T)（纯 key 范数惩罚） | 8.660 | 7.584 | 6.660 |
| sd_j(R_ψ)/T（含学习项） | 0 | 7.584 | **17.613** |
| mean_j(½‖k_j‖²)/T（逐行跨 key 平均，nats） | 21.82 | 18.86 | 16.93 |
| mean R_ψ/T（因果对平均，nats） | 0 | 18.21 | 43.89 |
| corr(R_ψ, ½‖k‖²) | – | 1.00 | 0.71 |

（口径说明：三列均为各自模型自身激活；标准模型的 H(p*_own)=2.006、sd_j(q·k/T)=3.704 与 psi_zero 的 2.984/2.442 不同——激活漂移所致，旧版曾误把 psi_zero 的参考值当作标准列。两行均值是不同口径：mean_j(½‖k_j‖²)/T 按行对全部 key 取均值，mean R_ψ/T 按因果可见对取均值，故 psi_zero 分别为 18.86 与 18.21，并非混用；trained 的 pure-norm 部分为 16.93、含学习项为 43.89。）

**读法**：psi_zero 的注意力被 key 范数惩罚压成近 one-hot（其自身 p*_own 熵 2.98 → 实际 H 1.07，KL 10.35）→ PPL 649。trained 并没有把注意力拉回点积注意力（KL 10.61，熵更低 1.03），而是把「纯 key 范数排序」替换成一个**查询相关、幅度更大的学习惩罚**（sd 17.6 nats，与 key 范数相关降到 0.71），从而把 LM loss 压低 1.22 nats；它找到的是另一个解，而不是标准解。注意两模型激活不同（注意力输出改变残差流），所以「KL 跨模型比较」有漂移混淆，但「trained 未接近点积注意力」与「trained 相对 psi_zero 有实质改进」两点在同一证据链下都成立。

---

## 3. 失效机制候选的判定（对应任务 2(a)(b)(c)）

### 3.1 (a) 尺度 / 温度 / key 范数惩罚 —— psi_zero 已因果定位；trained 与同一结构偏置一致但未分离（[Interpretation]）

- **结构性**：定理 2（R_ψ≥½‖k‖²、单侧支配、形状刚性）、定理 3（二次 ψ 是 penalized baseline）、定理 4（标准注意力不可表示）、定理 5（KL=惩罚的 log-MGF）、命题 6（相对偏置的 T-不变性）。
- **psi_zero（已证，控制变量）**：冻结 GPT-2 上的 α 消融 45.1→656.6 单调（α=0 即标准、α=1 即 psi_zero）；真实激活 sd 比 2.7、均值 18.9 nats、自身 p*_own 熵 2.98→实际熵 1.07、KL 10.35 nats。
- **trained（[Interpretation]，未与优化/容量分离）**：trained 与 psi_zero 同族（仅 ψ 参数不同），定理 2/4 的单侧支配与不可精确表示对它同样成立；训练健康（§3.3）且相对 psi_zero 改进 1.22 nats，注意力相对自身点积注意力 KL 仍 10.61（§2.3）。但本轮没有任何实验把「结构/容量不足」与「优化不充分/近似表示」分开（§6.5），因此「trained 的 9.1× 差距主要由结构偏置造成」只标为 [Interpretation]/待检验，由 F1/F2 重训 P2 判定。
- **两种极端形态**都有：既不是「近线性导致均匀」（softmax 饱和方向相反：key 惩罚方差大使注意力**过度尖锐/坍缩**），也不是「ψ 曲率爆炸」；是 key-only 偏置把内容相似度 q·k 淹没。

### 3.2 (b) 非对称 / 三角不等式 —— **次要，且非独立病根**

命题 7 给出精确积分式与 (1/8)(k−q)ᵀWᵀW(k−q) 上界：不对称是 O(‖k−q‖²·曲率变化) 的温和量（toy 中 0.00917），二次 ψ 本来对称。方向性效应经定理 1/5 来自 key 势 −ψ(k)，与 (a) 同源。没有证据支持「三角不等式破坏导致额外崩溃」。位置/列统计偏移作为 [Conjecture C9] 保留（需要 token/位置级测量才能证伪）。

### 3.3 (c) 优化病态 / 条件数 / 温度耦合 —— **不是主因（证据反对）**

- **训练动力学**（checkpoints/s3_results.json，995 步；落盘 checkpoint 为 step 995（日志 "Batch 984->995 complete"）；日志 step 999 的 loss=5.2573/gn=0.1048 来自随后一 batch、未再落盘，两者来源不同）：loss 首 10 步均值 **6.4633**、末 10 步 5.2271–5.6576、最小 5.2271（idx 988）、最大 6.6856（idx 48）；grad_norm 中位数 0.0615、均值 0.0672、最大 0.4784（idx 959，**clip=1.0 从未触发**）；无 NaN。val PPL step 500 = 234.8301 来自 report/s3_train_log.txt（s3_results.json 的 val_ppls 为空数组）。
- **条件数**：κ(H)∈[5,17]、λ_max≤17.4（命题 8），温和；ψ 有 ψ↦ψ+affine 的规范自由度（D_ψ 不变，softmax 行常数也给出平坦方向），属无害冗余。
- **温度耦合**：T 固定为 8，但由命题 6，T 对信号与 key 偏置同比例缩放，调 T 不能改变二者比值；实测 T 扫 4–64 最优仍 576.7 PPL。
- **「训练方向错误」措辞需更正**：相对 psi_zero，训练方向是对的（6.487→5.267 loss；648.66→221.93 PPL）；相对冻结基线，与**结构偏置一致（[Interpretation]，未与优化/容量分离）**，待 F1/F2 重训（P2）判定。若结构解释成立，剩下的「优化侧」限制是：ψ 要在 H⪰I 与非负 h_m 的刚性约束下用 256 个秩一单元去拟合「常数减 ½‖k‖²」这个凹目标（定理 2 的形状刚性），只能部分成功。BLOCKED_G2.md 的「bf16 未启用 80% / 梯度爆炸」猜测没有数据支持（且训练实际用了 bf16 autocast：train.py / run_s3_resumable.py 均设置 torch.autocast(dtype=bfloat16)，s3_train_log 正常）。

---

## 4. 两条可证伪修正建议（并给出被否证的修法）

### F1（推荐，最小改动）：参考锚定 / 中心化 Bregman 分数

$$s^{\mathrm{F1}}(q,k):=-\frac{D_\psi(k\|q)-D_\psi(k\|0)}{T}=\frac{\langle\nabla\psi(q)-\nabla\psi(0),\,k\rangle}{T}+\text{row const}.$$

推导：D_ψ(k‖q)−D_ψ(k‖0)=⟨∇ψ(q)−∇ψ(0),k⟩−ψ(q)+ψ(0)+⟨∇ψ(q),q⟩，后三项只依赖 q。**二次 ψ 时 ∇ψ(q)−∇ψ(0)=q，logits 精确等于 q·k/T（标准注意力）**；非二次时 query 进入非线性扩张特征 ∇ψ(q)−∇ψ(0)，key 线性进入，无 key 先验。实现代价：多算一个常量向量 ∇ψ(0)=Σ_mσ(b_m)w_m（每层 O(Md) 一次性，推理时每层一个常量）；参数与凸性不变。

**可检验预测**
- **P1（实现自检/单元测试，非可证伪预测）**：W=b=0 时代数恒等要求在同一评测协议下 loss 从 6.487 变为 3.809（切片）/ pooled test PPL 从 648.66 变为 **24.36**；不等即说明实现/重建有错（机制证伪看 P2/P3）。
- **P2（重训）**：相同协议（只训 ψ、995–5000 步）下 F1 的 test PPL 应远小于 221.93、并有望 ≤24.36×1.01，使 G2 成为对「非线性 query 几何是否有益」的真实检验；若 F1 忠实重跑仍 ≥5× 基线，则问题在优化/表达力而非 key 范数偏置（届时转向 F2 或放弃该类）。
- **P3（诊断）**：F1 的惩罚/偏差项 R^F1(q,k):=q·k−T·s^F1 在初始化时恒为行常数 ⇒ KL=0；对照当前设计初始化 KL=10.35 nats、sd 7.58 nats（已实测）。

**代价/风险**：key 侧非线性几何丢失（若「key 侧度量」是科学目标，用 F2）。

### F2（保留 key 几何的保守扩展）：解耦 key 势

$$s^{\mathrm{F2}}(q,k):=\frac{-D_\psi(k\|q)+c_\theta(k)}{T},\qquad c_\theta\ \text{无约束（线性或小 MLP），锚定初始化 }c_\theta(k)=D_\psi(k\|0).$$

锚定取 c_θ(k)=D_ψ(k‖0)=ψ(k)−ψ(0)−⟨∇ψ(0),k⟩ 时，对任意 ψ 有 s^F2=[−D_ψ(k‖q)+D_ψ(k‖0)]/T=F1（仅差行常数）；W=b=0 时 D_{ψ₀}(k‖0)=½‖k‖²，logits=q·k/T。**注意 c_θ≡ψ 并不退化为 F1**：F2(c=ψ)=⟨∇ψ(q),k⟩/T+行常数，与 F1 差 ⟨∇ψ(0),k⟩（外加与 k 无关的常数 ψ(0)），∇ψ(0)≠0 时随 k 变化、不是行常数。toy 反例（§5 ex4）：ψ=½‖x‖²+softplus(x₁)（b=0），q=(1,2)，k=(1,0)/(2,0)，T=1：F1=1.231059/2.462117，F2(c=ψ)=1.731059/3.462117，差 0.5/1.0=⟨∇ψ(0),k⟩（∇ψ(0)=(0.5,0)）。c_θ 的额外自由度允许学 key 侧几何，而不必把它和 query 特征绑死。

**可检验预测**
- **P1（实现自检/单元测试）**：初始化 loss/PPL 必须等于冻结基线（24.36 pooled / 3.809 切片），与 F1 同；不等即说明实现有错。
- **P2**：记相对 F1 的残余 key 偏置 Δ̃(k):=c_θ(k)−D_ψ(k‖0)−ψ(0)=c_θ(k)−ψ(k)+⟨∇ψ(0),k⟩（锚定 c_θ=D_ψ(k‖0) 时 Δ̃≡−ψ(0) 为 key-常数、sd_j(Δ̃)=0；若把锚定写成 c_θ=D_ψ(k‖0)+ψ(0) 则 Δ̃≡0）。预测 ① 训练中 sd_j(Δ̃(k_j))/T 与 val PPL 在每个 checkpoint 上正秩相关（预测 Spearman ≥0.7）；② 任何使 Δ̃ 随 k 非平坦的学习都会重新引入 key 先验并**恶化** PPL；若观察到非平坦 Δ̃ 改善 PPL，则本文「key 先验主导」的机制被证伪。
- **P3**：等预算下 F2 相对 F1 的增益只在 key 侧几何真的有用时出现；否则 F2≈F1。

### 被否证的修法（明确不要走）

- **只调温度 T / 行标准化**：由命题 6，q·k/T 与 ½‖k‖²/T 同除 T，相对量级 T-不变；实测 α=1 时 T∈{4,8,16,32,64} 最优 576.7 PPL（T=16），仍 23.7× 冻结基线。
- **对称 Jeffreys 散度**：D_J(k‖q)=½[D_ψ(k‖q)+D_ψ(q‖k)]；二次 ψ 时 −D_J/T=(q·k−½‖q‖²−½‖k‖²)/T，与 D_ψ(k‖q) 同样带 −½‖k‖² 惩罚，不能修复。

---

## 5. 精确小数值演示（N=3, d=2；Fraction + Decimal(50)）

**(ex1) 二次 ψ 的行排序翻转与「非等价」**：q=(2,0)，k₁=(2,0)、k₂=(3,0)、k₃=(0,0)，T=2。全部 logits 用有理数精确计算，softmax 用 50 位 Decimal：

| | j=1 | j=2 | j=3 | argmax |
|---|---|---|---|---|
| 标准 q·k/T | 2 | 3 | 0 | k₂ |
| D_{ψ₀}(k‖q)=½‖k−q‖² | 0 | 1/2 | 2 | – |
| −D/T | 0 | −1/4 | −1 | k₁ |
| (q·k−½‖k‖²)/T | 1 | 3/4 | 0 | k₁ |
| softmax(标准) | 0.259496 | 0.705385 | 0.035119 | 熵 0.713866 |
| softmax(Bregman 二次) | 0.465836 | 0.362793 | 0.171371 | 熵 1.025992 |

两列 Bregman logits 逐项差恰为行常数 ½‖q‖²/T=1（match_up_to_row_const=true）；softmax 相同但**与标准不同**，argmax 从 k₂ 翻到 k₁。

**(ex2) 非二次的精确分解与不对称**：ψ(x)=½‖x‖²+softplus(x₁)（单单元 w=(1,0),b=0），q=(0,0)，k=(1,0)。
s_direct=∇ψ(q)·k−ψ(k)=−1.3132616875；s_decomp=q·k−½‖k‖²−h=−1.3132616875（差 0），其中 h=softplus(1)−σ(0)·1=0.8132616875 ≥ log(1+e^{−1})=0.3132616875（验证定理 2 下界）。不对称：D(k‖q)=0.6201145070，D(q‖k)=0.6109440717（差 0.0091704353）；k=(2,0) 时 D(k‖q)=2.4337808305、D(q‖k)=2.3278133255（差 0.1059675）。

**(ex3) 行扭曲恒等式数值校验**（ex1 数据）：p*=(0.25949646,0.70538451,0.03511903)，p_ψ=(0.46583557,0.36279310,0.17137133)。直接算 KL(p*‖p_ψ)=0.261521964215；公式 E_{p*}[R]/T+log E_{p*}[e^{−R/T}]=0.261521964215（绝对差 3×10^−60，Decimal 60 位下）；倾斜恒等式 p_ψ∝p*e^{−R/T} 最大误差 1×10^−60。

**(ex4) F1 vs F2(c=ψ) 反例与锚定恒等式**（ψ=½‖x‖²+softplus(x₁)，b=0，q=(1,2)，k=(1,0)/(2,0)，T=1）：∇ψ(0)=(0.5,0)、ψ(0)=log2=0.693147；F1 得分（=⟨∇ψ(q)−∇ψ(0),k⟩）为 1.231059 / 2.462117，F2(c=ψ) 得分（=⟨∇ψ(q),k⟩）为 1.731059 / 3.462117，差 0.5 / 1.0=⟨∇ψ(0),k⟩（非行常数）。锚定 c_θ(k)=D_ψ(k‖0) 时 s^F2−s^F1=ψ(q)−⟨∇ψ(q),q⟩−ψ(0) 与 k 无关（行常数），Δ̃(k)≡−ψ(0) 为 key-常数；W=b=0 时 F1 得分=q·k 精确成立。以上四项均由 src/bregman_check.py 的 F2_* 检查逐位核对。

---

## 6. 假设、局限与尚未验证

1. **重建 vs 当前代码**：§1.3/§2.3 是在内存里按路线图 per-head 版（ψ 维 64、T=8）重建并在 CPU 上只读前向。3 切片（rows [0,1]/[100,101]/[200,201]）均值 loss 为 3.6564（标准）/6.2725（psi_zero）/5.1496（trained），与 01 日志末步 train loss（step 995 落盘；step 999=5.2573）同量级，且三切片排序一致；但它不是当前 attention.py（已改成单头 768 维、时间晚于 G2 封锁）。在当前文件下重跑与本笔记数值不可直接比较；建议先决定采用哪版架构。torch 读数可由 python src/bregman_check.py --torch-repro 复跑（可选，CPU 只读，需 torch + 本地 HF gpt2 缓存）。
2. **切片与 pooled 的差异**：偏移方向翻转——标准单切片 PPL/pooled=1.85×（切片更难）、trained 0.873×（切片更易）、psi_zero 1.01×；片内相对差值捕获 pooled 对数差的 81.6%（psi_zero）/66.0%（trained）；绝对值不外推到全 test。
3. **KL 诊断的跨模型混淆**：psi_zero、trained 与标准模型的激活各不相同（残差流漂移），KL 是各模型对**自身**点积注意力的距离；「trained 未接近点积注意力」的稳健表述限于各自激活内比较。
4. **G1 数值**：k2_k5_results.json 报逐层 0.1984…0.9732（layer 11 最小、layer 6 最大），均值 0.579。复算用其 _compute_hessian_deviation 公式在 s3_step_995.pt 上：q∼N(0,0.1²)（与 train.py 日志处 torch.randn(16,dim)*0.1 同尺度）均值 1.55；q∼N(0,I) 1.41；q∼N(0,3²) 0.96（随尺度增大而下降）。G1 规格为 100 个 val batch 的平均激活 h̄，与自选高斯采样不是同一口径，故 0.579 与 1.55 不矛盾但无法由快照精确复算；保持「G1 只引用报告值、不作本文证据」。
5. **未证伪的边界**：定理 4 是不可精确表示；在有界 key 集上可近似表示没有被排除（trained 的部分改进就是近似证据）。命题 6 的 1/√2 用各向同性高斯、sd_k 为退火联合标准差，真实 key 更重尾/各向异性，故只作量级直觉，实测比值 2.7 才是本模型的数。
6. **C9（位置偏置）** 未测量；**F1/F2 未重训**：P1 是实现自检（代数恒等），P2/P3 是待检验预测而非结论。
7. **可复核性**：默认机检 src/bregman_check.py（纯 stdlib，29 checks：toy ex1–ex3、定理 1/2/5、命题 6/7/8、F1/F2 反例与锚定、01 只读 JSON 统计、切片/pooled 相对差值）与 tests/test_bregman_check.py（10 tests）；纯 stdlib 路径不 import torch、不写文件。依赖 torch 的读数（多切片、α/T 扫描、逐层谱、自身激活诊断、G1 尺度）由可选 --torch-repro 复算，结果 JSON 对应块带 reproducible_from 字段。
8. **写入范围**：仅在 04 的 cross_world_rsi 下写 4 个文件（notes/34、results/34、src/bregman_check.py、tests/test_bregman_check.py——后两者为 V9 审稿后经明确允许新增）；未改 01/13/14 与 notes/36；未运行 01 的训练/评测脚本，仅只读 checkpoint 与缓存 token 做 CPU 数值核对。

---

## 7. 修订记录（V9 审稿后，2026-12-25）

| 编号 | 修订 |
|---|---|
| M1 | F2 锚定改为 c_θ(k)=D_ψ(k‖0)（对任意 ψ 有 F2≡F1；W=b=0 时 =½‖k‖²）；残余偏置改定义为 Δ̃(k):=c_θ(k)−D_ψ(k‖0)−ψ(0)=c_θ(k)−ψ(k)+⟨∇ψ(0),k⟩；明确 **c_θ≡ψ 不等于 F1** 并加反例（§4、§5 ex4：F1 1.231059/2.462117 vs F2(c=ψ) 1.731059/3.462117，差 0.5/1.0=⟨∇ψ(0),k⟩）；P2 的 Spearman 预测对 Δ̃ 重写；F1 保留。 |
| M2 | §0 第 1 条、§1.2 末句、§3.1 标题/正文、§3.3 末条、§6 均降级：psi_zero 的失败由 α 消融因果定位（已证，仅冻结 GPT-2 上），trained 的 9.1× 差距与同一结构偏置一致但未与优化/容量分离，统一标 [Interpretation]；不再使用「主因、已证」「最优点本身偏了」的措辞。 |
| M3 | 新增 src/bregman_check.py 与 tests/test_bregman_check.py（纯 stdlib 复算 toy/恒等式/F1-F2 反例/01 只读统计/切片相对差值；可选 --torch-repro 复算 torch 读数）；§1.3 改报 3 切片并写清切片↔pooled 偏移方向翻转与「656.57≈648.66 不能单独当强证据」；§6.2 重写；JSON 的 cpu_reproduction / ablation_* / checkpoint_spectrum_* / activation_diagnostics / g1_scale_check 加 reproducible_from 字段（toy_exact 标纯 stdlib）。 |
| m1 | 定理 2 补上 b_m≠0 时只依赖 q 的残差 −Σ_mσ(z_m(q))b_m，并改写证明与单侧支配表述（b=0 时 s_ψ≤s₀ 逐点；b≠0 时 s_ψ+Σσ(z_q)b≤s₀）。 |
| m2 | 命题 8：λ_min≥1 改写为「取等 ⟺ 存在与 W 所有行正交的方向（rank W<d）；满列秩时 λ_min>1 严格」；注明实测条件数 9.9（最大 17.2）以 λ_min=1 计，是真实 κ 的上界（λ_max 型）。 |
| m3 | 命题 7 常数 ¼→1/8（证明补 ∫₀¹|1−2t|dt=½、σ'≤¼ ⇒ 1/8），并注明 V9 实测 max|diff|/quad=0.038、本脚本 max|diff|/(quad/8)=0.098。 |
| m4 | §2.3 表把均值拆成两行：mean_j(½‖k_j‖²)/T = 18.86→16.93（psi_zero→trained）与 mean R_ψ/T（因果对）= 18.21→43.89，不再混用 mean_pen 与 mean_R。 |
| m5 | G1 逐层范围改为 0.1984–0.9732（layer 11 最小、layer 6 最大），两处同步。 |
| m6 | 首 10 步 loss 均值改为 6.4633（由 s3_results.json 重算）；α=0.1 改为 1.65×（74.31/45.12）。 |
| m7 | §2.3 的「标准 GPT-2」列改为标准模型自身激活实测（H=2.006、sd_qk=3.704、sd_keypen=8.660、mean_pen=21.82；由 --torch-repro 的 c_attn hook 算得），并注明与 psi_zero 的 2.984/2.442 不同；不再复用 psi_zero 参考值。 |
| m8 | F1/F2 的 P1 改称「实现自检/单元测试（代数恒等）」——不等只说明实现/重建有错；机制证伪由 P2/P3 承担。 |
| m9 | 更正 G1 复算口径：用 q∼N(0,0.1²)（与 train.py 日志处 *0.1 相同，原文误写 0.01²）得 1.55；补 q∼N(0,I)=1.41、q∼N(0,3²)=0.96，并说明 G1 规格为 100 个 val batch 的平均激活 h̄、不矛盾但不可精确复算。 |
| m10 | 注明 995 是落盘 checkpoint（日志 Batch 984->995）、日志 step 999 loss=5.2573 来自随后一 batch 未落盘；val PPL step 500=234.8301 来自 report/s3_train_log.txt（s3_results.json 的 val_ppls 为空）。 |
| m11 | 「上限受限」改为「单侧支配 + 形状刚性」：177.4 nats 预算远大于 ½‖k‖² 均值 18.9/sd 7.6 nats，真正约束是 R 由 256 个秩一软阈值单元组成且经 σ(z_m(q)) 查询相关（实测 sd 7.58→17.61）。JSON claim T2 同步。 |
| m12 | 定理 4 推论改为更强的「本族任何成员都达不到 q·k+行常数（缺口≥½‖k‖²，除非 ‖k_j‖² 行内为常数）」；二次成员是唯一使双线性部分匹配 q·k/T 的候选，其不可消除缺口正是 −‖k‖²/(2T)。JSON claim T4 同步。 |
| 重跑 | python src/bregman_check.py → 29/29 PASS；python -m pytest -q tests/test_bregman_check.py → 10 passed；python src/bregman_check.py --torch-repro → 多切片/α/T/谱/诊断/G1 尺度与 JSON 一致（并修复了复算脚本中 α/T 扫描误复用 layer-0 权重的 bug 后重跑）。 |

