# 03 — 谱系 RSI 与「过拟合→先验」：可证伪的数学形式化

> 角色：研究组 C（理论：谱系 RSI / 过拟合→先验）｜日期：2026-12-25
> 只读依据：\`BRIEF.md\`；13 的 \`1055\`/\`1058\`/\`1061\`/\`0956\`/\`1136\`/\`1418\`/\`1634\`/\`1635\`/\`1639\`、\`00_CHARTER.md\`、\`00_CHARTER_B.md\`、\`02_ROADMAP.md\`；14 的 \`00_CHARTER.md\`、\`PROGRESS.md\`、\`docs/0015\`、\`docs/0020\`、\`docs/0038\`；04 的 \`rsi_probe/README.md\`、\`rescue/REPORT.md\`。
> 边界：只写本文件；未改 13/14/04 任何文件；无联网、无 git、无 GPU。\`ln\` 为自然对数；不引外部文献。每条结论标 \`[Theorem]\`/\`[Lemma]\`/\`[Proposition]\`/\`[Conjecture]\`/\`[Empirical fit]\`。

## 核心结论（4 行）

1. **已证（条件性）**：过拟合残差 $r_g(h):=\hat R_g(h)-R_g(h)$ 以 Gibbs 倾斜 $e^{-n_g r_g(h)}$ 进入下一代先验 $P_{g+1}$；后代泛化保证由目标好假设 $h^\dagger$ 的 KL 价格 $\ln(1/P_{g+1}(h^\dagger))$ 控制。残差成为**正知识**的显式充分条件：$n_g[\varepsilon_g+r_g(h^\dagger)+\beta_g]+\ln(1/Q_g(h^\dagger))<\ln(1/P_0(h^\dagger))$（$\varepsilon_g\le 2\kappa_g+\nu$ 为源世界超出风险、$\kappa_g\le\mathrm{TV}(P_{w_g},P_{w_{g+1}})\le\sqrt{\tfrac12\mathrm{KL}}$ 为世界重叠亏量、$\beta_g=\sqrt{\ln(2N/\eta)/(2n_g)}$ 为过拟合半径）：T1/T2 成立且前代先验已浓缩在稳定结构上时成立；T1/T2 失效→先验质量指数小（**归零**）；高方差/小样本→符号随机（方向仅）。
2. **已证（条件性）**：每代在**独立新验证样本**上经 sound 闸门（假阳性 $\le\alpha/G$，阈值 $\delta+c_m$，$c_m=\sqrt{2\ln(G/\alpha)/m}$）接受，接受代在跨世界漂移 $\kappa_g$ 下有效推进 $\ge\delta-2\kappa_g$：$T_{G+1}\le T_1+2\sum_g\kappa_g-\delta|A|$（$T_g:=R_{w_g}(\rho_{g-1})$）。同世界 $\kappa=0$ 时接受 $K$ 代累计降 $\ge K\delta$（受地板封顶）；相对型 $\lambda$ 给复利 $T_{G+1}\le(1-\lambda)^GT_1+2\kappa/\lambda$。跨代增益 $\gamma_g$（留出族上后代修改器减父代）充分条件：$\delta>2\bar\kappa_\Lambda$ 且每代 $\gamma_g\ge\delta-2\bar\kappa_\Lambda>0$，$\ge2$ 连续正代才称 compounding。
3. **已证（反例/上界）**：无验证时无条件传递可致严格负迁移（精确有理反例：$R_B$ 期望 $1/2$ vs 基线 $1/3$，增 $1/6$；另有 T1 成立、残差致负的 $+1/15$ 例）。T1/T2 失效→结构性归零（非负）；固定 $\delta$ 下正代次数 $\le(T_1+2\sum\kappa_g-R_{\min})/\delta$，见底后零增益→饱和。对齐 13 D3B（$1/80=0.0125$，CI 含 0；目标骨架支持 $0.1/22\approx0.0045$）、C51（$-50{,}443$ 反转）、C52（$+210{,}535$ 方向仅）、1635 判据 3/4/5、14 C5 饱和与 C6–C8 族外全 0、04 rsi_probe 被恒定 $\mathrm{lr}=2\times10^{-3}$ 击败。
4. **猜想/判据**：把谱系 RSI 写成可预注册判据 P1–P6 与必败条件 F1–F5，逐条对齐 13 G4/L4、G5a 与 14 C4（§5）。**现状 OPEN**：13 的 G4 为 5/5 \`DEVICE_READY_SCOPED\`、0 MET；14 C4 仅单步 $+10.0$，C5 起饱和，族外全 0。谱系 RSI 作为实有现象仍是猜想。

---

## 0. 共享符号与新增符号

沿用 BRIEF §1：$w\in\mathcal{W}$，$P_w$，风险 $R_w(h)=\mathbb{E}_{P_w}[\ell(h(X),Y)]$，$E\in\mathfrak{E}$，$\rho:(E,D_t)\to h$，$\Delta_{S\to t}$，三条件 T1（机制不变性）/T2（支持重叠）/T3（可识别性）。本文设 $|\mathcal{H}|=N<\infty$、$\ell\in[0,1]$（§6 讨论局限）。

| 新记号 | 含义 |
|---|---|
| $w_g,D_g,n_g;H_g$ | 第 $g$ 代世界、i.i.d. 样本、样本量、独立留出评估集（不参与构建） |
| $R_g,\hat R_g$ | $R_{w_g}(h)$ 与 $\hat R_g(h)=\frac1{n_g}\sum_{i=1}^{n_g}\ell(h(X_i),Y_i)$ |
| $Q_g,Q_g^*,\hat Q_g$ | 第 $g$ 代先验（$Q_1=P_0$）、总体后验与经验 Gibbs 后验（D1） |
| $r_g(h)$ | 过拟合残差向量 $\hat R_g(h)-R_g(h)$（D2） |
| $P_{g+1}$ | 传给下一代的先验 $=\mathcal{O}_g(\hat Q_g)$（D3） |
| $\kappa_g,\omega_g$ | 世界差（T1/T2 合并代理）$\sup_h\lvert R_g-R_{g+1}\rvert$；重叠 $\omega_g:=1-\kappa_g$ |
| $\varepsilon_g(h),R_g^-$ | 超额风险 $R_g(h)-R_g^-$，$R_g^-:=\min_{\mathrm{supp}(Q_g)}R_g$ |
| $\beta_g(\eta)$ | 过拟合半径 $\sqrt{\ln(2N/\eta)/(2n_g)}$（E4）；$\eta$ 为置信失败概率 |
| $V=(m,\delta,\alpha);\ c_m$ | 验证闸门（闸门样本量 $m$）；阈值 slack $c_m=\sqrt{2\ln(G/\alpha)/m}$（D4） |
| $\rho_g,\tilde\rho_g,\rho_0;A$ | 接受后/候选/初始承接器（$\in\mathcal{R}$）；被接受代集合 |
| $\mathcal{R}$ | 承接器/策略族；$\sup_{\rho},\inf_{\rho}$ 取在 $\rho\in\mathcal{R}$ 上 |
| $T_g=R_{w_g}(\rho_{g-1})$ | 第 $g$ 代势（E7） |
| $M_g,\gamma_g,\Gamma_G;\Lambda,K$ | 修改器、跨代增益、累计增益（D5）；$K\ge3$ 个留出族 $\tau_k$ |

**基本事实**：$\ell\in[0,1]$ 时 $|R_g(h)-R_{g+1}(h)|\le \mathrm{TV}(P_{w_g},P_{w_{g+1}})\le\sqrt{\tfrac12\mathrm{KL}(P_{w_g}\|P_{w_{g+1}})}$（第一式因 $\mathbb{E}_P f-\mathbb{E}_Q f\le \mathrm{TV}\cdot1$；第二式 Pinsker）。故 $\kappa_g$ 同时被 TV 与 KL 两种世界重叠控制：$\omega_g$ 大 $\Leftrightarrow$ T1 小 $\kappa$；TV/KL 小 $\Leftrightarrow$ T2。

**符号归属表（与 01/02 对齐）** 下表固定三份笔记的同名符号各指什么；**本文只声明 03 的口径，不改 01/02 文件**（01/02 侧的改名由汇总统一裁决）。

| 符号 | 01（A） | 02（B） | 03（本文）口径与处理 |
|---|---|---|---|
| $\varepsilon$ | $P_S(A)\le\varepsilon$：无支持上界（小=最坏） | $\varepsilon:=1/B\in(0,1]$：密度比重叠（大=最近） | 本文只写带下标 $\varepsilon_g(h):=R_g(h)-R_g^-\in[0,1]$（超额风险）；不引用无下标 $\varepsilon$；跨笔记引用写全称「事件质量上界」或「密度比重叠 $\varepsilon_B$」 |
| $\eta$ | — | $\eta_{T1}$ 机制缺口；$H_t^\nu$ 风险松弛（02 已改记 $H_t^\nu$） | 本文 $\eta\in(0,1)$ 仅为 $\beta_g(\eta)$ 的置信失败概率（好事件 $\mathcal{E}_\eta$ 的补）；与 $\eta_{T1}$ 无关；$\nu$ 两侧同为风险松弛（02 的 $H_t^\nu$ 与本文 $G_{g+1}(\nu)$） |
| $\kappa$ | — | $\kappa_{\mathrm{cov}}=\ln(1/\pi_E(H_t^\nu))$ 覆盖缺口（02 已改记 $\kappa_{\mathrm{cov}}$） | 本文 $\kappa_g:=\sup_{h}\lvert R_g-R_{g+1}\rvert$ 为世界漂移（T1/T2 合并代理；见 §2 Remark）；与 02 的 $\kappa_{\mathrm{cov}}$ 区分，引用覆盖缺口时写 $\kappa_{\mathrm{cov}}$ |
| $\gamma_g$ | $\gamma_g=\Delta_{w_{\le g}\to w_{g+1}}$（投向单个下一代世界），另有 $\gamma_g^{\mathrm{inc}}$ | — | 本文按 Def 5：父 vs 子修改器在 $K$ 留出族 $\Lambda$ 上平均；两文定义域不同，跨笔记引用以本文 Def 5 为「跨代修改器增益」口径；01 的 $\gamma_g$ 建议记 $\Delta_g^{\mathrm{next}}$（待汇总统一） |
| $\delta$ | 闸门边际 $\delta$ | 置信水平 $\delta\in(0,1)$（失败概率） | 本文 $\delta$ 只作闸门边际；失败概率一律用 $\alpha$ 或 $\eta$（与 01 同、与 02 的 $\delta$ 不混用） |
| $m$ | 源样本数 $m$ | 源样本数 $m$ | 本文 $m$ 只指闸门验证样本量（$V=(m,\delta,\alpha)$；需要时写 $m_g$）；各代数据样本量记 $n_g$ |
| $\pi$ | 搬运映射 $\pi:\mathcal{X}_S\to\mathcal{X}_t$ | 先验 $\pi_0,\pi_E$ | 本文不用 $\pi$（先验记 $Q_g$、$P_{g+1}$） |
| $L$ | 损失上界 $\ell\in[0,L]$ | 不用 $L$（归一化 $[0,1]$） | 本文 $L$ 只指压缩税（对数保持损失）；损失上界统一取 $1$ |
| $r$ | — | $r:=R_S(h)$ 源风险 | 本文只用带下标 $r_g(h):=\hat R_g(h)-R_g(h)$（残差向量）；不写无下标 $r$ |
| $\tau$ | $\tau:=\mathrm{TV}(L_{s0}(E),L_{s1}(E))$；也作任务 $\tau$ | — | 本文 $\tau_k$ 只指留出世界/族；P2 统计 slack 记 $\tau_{\mathrm{hol}}$（原 $\tau$ 改名） |

**T1/T2/T3 口径**：三词词面在三份笔记一致；但 T2 的量化不同——01 是事件质量下界（最弱）、02 是全局密度比（最强）、本文不用前两者的公式而用 $\kappa_g$（合并代理）+ 先验对好集质量。本文定理只在自己的量化下成立；把一个笔记的「T2 失效」直接搬到另一笔记不成立（详见 06 §4.3）。

---

## 1. 定义

**[Definition 1]（谱系）** 长度 $G$ 的谱系是
$$\mathcal{L}_G=\big(w_1,\dots,w_G;n_1,\dots,n_G;Q_1,\dots,Q_G;E_1,\dots,E_G;\rho_1,\dots,\rho_G\big),$$
满足：(i) **信息顺序**：$E_g,\rho_g,Q_{g+1}$ 只依赖 $D_{\le g}$ 与内部随机性，不读 $w_{>g}$ 与留出评估集；(ii) **继承包** $E_g$ 为版本化对象（先验/候选/适用条件/失败记录/来源谱系，14 §2、BRIEF §1），可写为 $E_g=(\text{prior }Q_g,\text{data summary},r_g,\text{provenance})$；(iii) **承接器** $\rho_g=\rho(E_g,D_g^{\mathrm{pub}})$，用独立留出 $H_g$ 评价，同预算同评价器（13 G4 判据 1、14 D1–D9）；(iv) 验证/压缩见 Def 4。

**[Definition 2]（过拟合残差向量）** 固定第 $g$ 代先验 $Q_g$。定义总体后验与 Gibbs 经验后验
$$Q_g^*(h):=\frac{Q_g(h)e^{-n_gR_g(h)}}{Z_g^*},\quad Z_g^*:=\sum_h Q_g(h)e^{-n_gR_g(h)};\qquad \hat Q_g(h):=\frac{Q_g(h)e^{-n_g\hat R_g(h)}}{Z_g},\quad Z_g:=\sum_h Q_g(h)e^{-n_g\hat R_g(h)}.\tag{D1}$$
$$r_g(h):=\hat R_g(h)-R_g(h)\quad(h\in\mathcal{H});\qquad \hat Q_g(h)=Q_g^*(h)\frac{e^{-n_g r_g(h)}}{Z_g'},\quad Z_g':=\sum_h Q_g^*(h)e^{-n_g r_g(h)}.\tag{D2}$$
$r_g$ 即把总体后验扭成经验后验的**样本特异指数倾斜向量**：$r_g(h)<0$ 表示 $D_g$ 让 $h$ 看起来比真实更好（过拟合到 $h$）。$\mathbb{E}_{D_g}[r_g(h)]=0$，但它在下一世界是随机噪声还是稳定结构，取决于 T1/T2 与前代先验质量（见 Prop 1.4）。

**[Definition 3]（过拟合→先验的传递）** 第 $g$ 代继承包产生下一代先验：
$$P_{g+1}:=\mathcal{O}_g(\hat Q_g)\quad(\text{缺省 }\mathcal{O}_g=\mathrm{id}\Rightarrow P_{g+1}=\hat Q_g).\tag{D3}$$
「$E_{g+1}$ 含 $r_g$」的精确含义：$\ln P_{g+1}(h)=\ln Q_g^*(h)-n_g r_g(h)+\text{const}$；$r_g(h)<0$ 时 $h$ 的下一代先验质量提高 $e^{-n_g r_g(h)}$ 倍。无验证/压缩时，不稳定残差被直接复制。

**[Definition 4]（验证/压缩算子 $\mathcal{O}=\mathcal{V}\circ\mathcal{S}\circ\mathcal{C}$）**
- **选留** $\mathcal{S}_A$：保留原子集 $A\subseteq\mathcal{H}$，$\mathcal{S}_A(P)(h)=P(h)\mathbf{1}[h\in A]/P(A)$。
- **压缩** $\mathcal{C}$：有描述长度上限的映射（top-$k$ 截断、合并不可分原子、量化）；**压缩税** $L$：若 $\mathcal{C}(P)(h^\dagger)\ge e^{-L}P(h^\dagger)$，称对数保持损失 $L$。top-$k$ 保留总质量 $R_c\ge1-\epsilon_c$ 时，保留原子的 $L\le\ln(1/R_c)\le\epsilon_c/(1-\epsilon_c)$；被剪掉原子无保证。
- **统计检验闸门** $V=(m,\delta,\alpha)$：用独立、与候选构造及历史数据无关的新鲜 $S_g$（$|S_g|=m$, i.i.d. $P_{w_g}$），
$$\hat\Delta_g:=\hat R_{S_g}(\rho_{g-1})-\hat R_{S_g}(\tilde\rho_g)\ \ge\ \delta+c_m\ (c_m:=\sqrt{2\ln(G/\alpha)/m})\ \Rightarrow\ \rho_g:=\tilde\rho_g,\ \text{否则}\ \rho_g:=\rho_{g-1}.\tag{D4}$$
**soundness**：真增益 $\Delta_g:=R_{w_g}(\rho_{g-1})-R_{w_g}(\tilde\rho_g)<\delta$ 时 $\mathbb{P}(\text{accept})\le\alpha/G$（Lemma 2 证明）。**completeness**：$\Delta_g\ge\delta+c_m+\tau$ 时高概率接受（取决于提案）。拒绝=回滚/弃权（14 负迁移抑制；13 未通过不 apply）。多候选池 $C$ 时 $\alpha\to\alpha/(GC)$。常数 $2$ 来自 $d_i=\ell(\rho_{g-1})-\ell(\tilde\rho_g)\in[-1,1]$（极差 $2$）的 Hoeffding $\mathbb{P}(\hat\Delta-\Delta\ge t)\le e^{-mt^2/2}$。

**[Definition 5]（跨代增益、后辈修改器更好、compounding）** 修改器 $M_g:(E_0,D)\mapsto\rho$（$M_0$ 父代）。设 $\Lambda=\{\tau_1,\dots,\tau_K\}$（$K\ge3$，未参与任何 $M_g$ 开发）为留出世界/族，各给同预算 $n$ 的公开数据 $D_k$。记 $R_{M_g}(\tau_k):=\mathbb{E}[R_{\tau_k}(\rho_{M_g}(E_0,D_k))]$，
$$\gamma_g:=\frac1K\sum_{k=1}^K\big[R_{M_{g-1}}(\tau_k)-R_{M_g}(\tau_k)\big],\qquad \Gamma_G:=\sum_{g=1}^G\gamma_g.\tag{D5}$$
**后辈的修改器更好**：$\gamma_g>0$ 且有统计证书（配对 95% 区间下界 $>0$ 或精确符号检验 $p<\alpha$），且同 $E_0$/同预算/同可见信息/同评价器（13 G4、14 C4）。**compounding**：至少两代相邻 $\gamma_g>0$ 且有结构变化（非固定候选集单次重排、非仅「不下降」；13 G5a、14 §2）。$\Gamma_G$ 为累计增益。

---

## 2. 过拟合→先验的传递条件（Theorem 1）

设定：$g+1$ 代用先验 $P_{g+1}$（由 $D_{\le g}$ 构造、**独立**于 $D_{g+1}$），$D_{g+1}$ 为 $n_{g+1}$ 个 i.i.d. $P_{w_{g+1}}$ 样本，$Q_{g+1}(h)\propto P_{g+1}(h)e^{-n_{g+1}\hat R_{g+1}(h)}$，$K_{g+1}:=\mathrm{KL}(Q_{g+1}\|P_{g+1})$。

**[Lemma 1]（Gibbs 变分 + KL 上界 + PAC-Bayes）** 对任意 $h^\dagger\in\mathcal{H}$：
(a) $\mathbb{E}_{Q_{g+1}}[\hat R_{g+1}]+\frac{K_{g+1}}{n_{g+1}}\le \hat R_{g+1}(h^\dagger)+\frac1{n_{g+1}}\ln\frac1{P_{g+1}(h^\dagger)}$；
(b) $0\le K_{g+1}\le n_{g+1}$；
(c) 以概率 $\ge1-\alpha$（对 $D_{g+1}$）对所有分布 $Q$：$\mathbb{E}_Q[R_{g+1}]\le \mathbb{E}_Q[\hat R_{g+1}]+\sqrt{\frac{\mathrm{KL}(Q\|P_{g+1})+\ln(2/\alpha)}{2n_{g+1}}}$。
*证.* (a) $\mathbb{E}_{\hat Q}[\hat R]+\frac1n\mathrm{KL}(\hat Q\|P)=-\frac1n\ln Z\le \mathbb{E}_{Q'}[\hat R]+\frac1n\mathrm{KL}(Q'\|P)$（Gibbs），取 $Q'=\delta_{h^\dagger}$。(b) $\frac1n\mathrm{KL}(\hat Q\|P)=-\mathbb{E}_{\hat Q}[\hat R]-\frac1n\ln Z\le \mathbb{E}_P[\hat R]-\mathbb{E}_{\hat Q}[\hat R]\le1$（Jensen 给 $-\ln Z\le n\mathbb{E}_P[\hat R]$）。(c) 标准 Gibbs PAC-Bayes 不等式（变化测度 + Hoeffding），不重证。∎

**[Theorem 1]（PAC-Bayes 传递界）** 对任意 $h^\dagger\in\mathcal{H}$、$\alpha\in(0,1)$，以概率 $\ge1-\alpha$（对 $D_{g+1}$）：
$$\mathbb{E}_{Q_{g+1}}[R_{g+1}]\le \hat R_{g+1}(h^\dagger)+\frac1{n_{g+1}}\ln\frac1{P_{g+1}(h^\dagger)}+\sqrt{\frac{K_{g+1}+\ln(2/\alpha)}{2n_{g+1}}}-\frac{K_{g+1}}{n_{g+1}}\tag{E1}$$
$$\le \hat R_{g+1}(h^\dagger)+\frac1{n_{g+1}}\ln\frac1{P_{g+1}(h^\dagger)}+B(n_{g+1},\alpha),\qquad B(n,\alpha):=\max\Big\{\sqrt{\frac{\ln(2/\alpha)}{2n}},\frac18+\frac{\ln(2/\alpha)}{n}\Big\}.\tag{E2}$$

> 注：(E1)(E2) 与 Lemma 1 均需 $n_{g+1}\ge1$；$n_{g+1}=0$ 退化为先验即预测 $\mathbb{E}_{P_{g+1}}[R_{g+1}]$（Prop 3(b) 的用法）。

*证.* (E1) 由 Lemma 1(a)(c) 相减合并。对 (E1) 末项 $\psi(K):=\sqrt{\frac{K+c}{2n}}-\frac Kn$（$c=\ln(2/\alpha)$）求导得 $K^*=n/8-c$；$n\ge8c$ 时 $\max\psi=\psi(K^*)=\frac18+\frac cn$，$n<8c$ 时 $\max_{[0,n]}\psi=\psi(0)=\sqrt{\frac{c}{2n}}$。∎

**[Corollary 1.1]（KL 价格）** 同一 $h^\dagger,\alpha,n_{g+1}$ 下，无继承基线用 $P_0$（如均匀 $1/N$）。因 (E2) 后两项相同，
$$\text{（无继承界）}-\text{（继承界）}=\frac1{n_{g+1}}\ln\frac{P_{g+1}(h^\dagger)}{P_0(h^\dagger)}=\frac1{n_{g+1}}\big[\mathrm{KL}(\delta_{h^\dagger}\|P_0)-\mathrm{KL}(\delta_{h^\dagger}\|P_{g+1})\big].\tag{E3}$$
故**继承使保证界严格改善 $\iff P_{g+1}(h^\dagger)>P_0(h^\dagger)$**（$P_0$ 与 $P_{g+1}$ 赋予 $h^\dagger$ 的 KL 价格之差除以 $n_{g+1}$）；若质量在错误假设上，价格上升，保证变差（§4 反例）。

**[Corollary 1.2]（显式过拟合/重叠/样本数条件）** 设 $R_{g+1}(h^\dagger)\le R^*_{g+1}+\nu$（$\nu\ge0$），$R_g^-:=\min_{\mathrm{supp}(Q_g)}R_g$，$\varepsilon_g(h^\dagger):=R_g(h^\dagger)-R_g^-$。**世界重叠事实**：$\varepsilon_g(h^\dagger)\le2\kappa_g+\nu$（因 $R_g(h^\dagger)\le R_{g+1}(h^\dagger)+\kappa_g\le R^*_{g+1}+\nu+\kappa_g$，$R_g^-\ge\min_{\mathcal{H}}R_g\ge R^*_{g+1}-\kappa_g$）。记好事件
$$\mathcal{E}_\eta:=\Big\{\max_{h\in\mathcal{H}}|r_g(h)|\le\beta_g(\eta)\Big\},\quad \beta_g(\eta):=\sqrt{\frac{\ln(2N/\eta)}{2n_g}},\qquad \mathbb{P}_{D_g}(\mathcal{E}_\eta)\ge1-\eta.\tag{E4}$$
在 $\mathcal{E}_\eta$ 上，若 $h^\dagger\in\mathrm{supp}(Q_g)$：
$$\ln\frac1{P_{g+1}(h^\dagger)}\le n_g\big[\varepsilon_g(h^\dagger)+r_g(h^\dagger)+\beta_g(\eta)\big]+\ln\frac1{Q_g(h^\dagger)};\tag{E5}$$
且对每个 $h^\dagger\in G_{g+1}(\nu):=\{h:R_{g+1}(h)\le R^*_{g+1}+\nu\}$：
$$\ln\frac1{P_{g+1}(h^\dagger)}\ge n_g\big[\varepsilon_g(h^\dagger)-2\beta_g(\eta)\big]+\ln\frac{Q_g(h_g^-)}{Q_g(h^\dagger)},\quad h_g^-\in\arg\min_{\mathrm{supp}(Q_g)}R_g.\tag{E6}$$
故（继承界优于无继承 $P_0$ 界）的**显式充分条件**为
$$\boxed{\ n_g\big[\varepsilon_g(h^\dagger)+r_g(h^\dagger)+\beta_g(\eta)\big]+\ln\frac1{Q_g(h^\dagger)}<\ln\frac1{P_0(h^\dagger)}\ }\tag{C}$$
其分布无关最坏情形（$P_0$ 均匀）为
$$\boxed{\ n_g\big[2\kappa_g+\nu+2\beta_g(\eta)\big]<\ln\big(NQ_g(h^\dagger)\big)\ }\tag{C-worst}$$
（$Q_g(h^\dagger)=0$ 时 (C) 自动失败）。

*证.* (E5)：$\ln\frac1{P_{g+1}}=\ln Z_g-\ln Q_g(h^\dagger)+n_g\hat R_g(h^\dagger)$。在 $\mathcal{E}_\eta$ 上对 $h\in\mathrm{supp}(Q_g)$ 有 $\hat R_g(h)\ge R_g(h)-\beta_g\ge R_g^--\beta_g$，故 $Z_g=\sum_h Q_g(h)e^{-n_g\hat R_g(h)}\le e^{-n_g(R_g^--\beta_g)}$，即 $\ln Z_g\le -n_gR_g^-+n_g\beta_g$；又 $\hat R_g(h^\dagger)=R_g^-+\varepsilon_g+r_g$，代入得 (E5)。(C) 由 (E5)+(E3)。(C-worst) 代入 $\varepsilon_g\le2\kappa_g+\nu$、$r_g\le\beta_g$ 并用 $\ln(1/Q_g)+\ln N=\ln(N/Q_g)$。(E6)：$\ln Z_g\ge\ln(Q_g(h_g^-)e^{-n_g\hat R_g(h_g^-)})\ge\ln Q_g(h_g^-)-n_g(R_g^-+\beta_g)$ 且 $\hat R_g(h^\dagger)\ge R_g(h^\dagger)-\beta_g$，代入即得。∎

**[Corollary 1.3]（压缩税与选留）** 若 $\mathcal{C}(P_{g+1})(h^\dagger)\ge e^{-L}P_{g+1}(h^\dagger)$，则 $\ln\frac1{\mathcal{C}(P_{g+1})(h^\dagger)}\le \ln\frac1{P_{g+1}(h^\dagger)}+L$：Theorem 1 的界至多增 $L/n_{g+1}$（即压缩税），(C)/(C-worst) 左端加 $L$（(C-worst) 右端 $\ln(NQ_g)$ 减 $L$）。top-$k$ 截断保留质量 $R_c\ge1-\epsilon_c$ 时保留原子 $L\le\ln(1/R_c)$（税 $\le\frac{\epsilon_c}{(1-\epsilon_c)n_{g+1}}$），被剪原子无保证。选留 $\mathcal{S}_A$ 把 $Q_g(h^\dagger)$ 放大 $1/Q_g(A)$ 倍（改善 (C) 的 $\ln Q_g$ 项）但丢弃 $A$ 外原子。口径：**压缩税 $L$ 必须小于 (C) 的余量**。

**[Proposition 1.4]（残差何时为正知识/负迁移/噪声）**
**(I) 稳定结构（正知识）**：T1/T2 使 $\kappa_g\le\bar\kappa$、$\nu$ 忽略，且 $NQ_g(h^\dagger)\ge\rho>1$。一旦 $n_g(2\bar\kappa+2\beta_g(\eta))<\ln\rho$，(C-worst) 必然成立，继承界至少改善 $\frac1{n_{g+1}}[\ln(NQ_g(h^\dagger))-n_g(2\bar\kappa+2\beta_g)]>0$。**残差成为知识只因它落在已有先验质量/稳定结构上并被 T1/T2 保护**。
**(II) T1/T2 失效（归零或负迁移）**：若 $\min_{h\in G_{g+1}(\nu)}\varepsilon_g(h)\ge\Delta>2\beta_g$ 且 $n_g(\Delta-2\beta_g)-\ln(1/Q_g(h_g^-))\to+\infty$（显式假设 $Q_g(h_g^-)\ge q_0>0$ 时只需 $n_g(\Delta-2\beta_g)\to\infty$，余项 $O(\ln(N/q_0))$），则由 (E6) 对每个 $h\in G_{g+1}(\nu)$ 有
$$P_{g+1}(h)\le\frac{Q_g(h)}{Q_g(h_g^-)}e^{-n_g(\Delta-2\beta_g)}\ \Rightarrow\ P_{g+1}(G_{g+1}(\nu))\le\frac{1}{Q_g(h_g^-)}e^{-n_g(\Delta-2\beta_g)}\to0,$$
且 $\ln(1/P_{g+1}(h^\dagger))\ge n_g(\Delta-2\beta_g)+\ln\frac{Q_g(h_g^-)}{Q_g(h^\dagger)}\ge n_g(\Delta-2\beta_g)-\ln(1/Q_g(h_g^-))$；故只要该下界 $>\ln(1/P_0(h^\dagger))$（$P_0$ 均匀时为 $\ln N$）即 (C) 失败、继承保证劣于无继承。若继承包按弃权/回退不施加影响，下游风险=基线：**归零**；若源偏好把质量放在目标坏假设上（源世界反相关/残差污染），继承使目标风险严格增加：**负迁移**（§4 精确反例、1058 C51）。
**(III) 高方差/小样本（噪声）**：记阈值 $t:=\frac1{n_g}\ln(NQ_g(h^\dagger))-\varepsilon_g(h^\dagger)-\beta_g$（$P_0$ 均匀时 (C) $\iff r_g(h^\dagger)<t$）。只有 $t$ 落在临界 $t\approx0$ 附近时，成立概率才约 $1/2$（**[Heuristic]**；若 $r_g(h^\dagger)$ 的抽样分布关于 $0$ 对称且 $t=0$ 则严格为 $1/2$）；$t>0$ 时成立概率随 $t$ 指数趋近 $1$，$t<0$ 时指数趋近 $0$（尾界 $e^{-2n_gt^2}$ 型）。故当 $n_g(2\kappa+\nu+2\beta_g)$ 与 $\ln(NQ_g)$ 同阶时，界改善在 $0$ 附近波动 $\Theta(\sqrt{2n_g\ln(2N/\eta)})/n_{g+1}$ 量级。即「方向仅、区间含 0」（C52、04 probe）：因 $\mathbb{E}r_g=0$，期望方向可正，但单代不可靠，需闸门/更多样本/更小 $\mathcal{H}$。∎

**Remark（T1/T2 与 $\kappa_g$ 的口径）**：$\kappa_g$ 是 T1 与 T2 的**合并代理（充分不必要）**——两个机制相同但支持不同的世界也可有 $\kappa_g$ 大；$\kappa_g$ 小也不保证 01 的事件质量下界或 02 的全局密度比。本文以「$\kappa_g$ 小（T1 侧）+ $P_{g+1}(G_{g+1}(\nu))$ 正下界（T2 侧）」作工作口径，不声称与 01 的「事件质量」版或 02 的「全局密度比」版 T2 等价（强弱见 §0 口径段与 06 §4.3）。$\varepsilon_g$ 需知 $h^\dagger$ 与 $R_g$（实际由验证世界估计）$\leftrightarrow$ T3，否则报界或 UNTESTABLE（1418 三值分支）。D3B 的 $0.1/22\approx0.0045$ 是 T2 失败定量实例：目标真骨架 $(3,2,0)$ 在源出题器下概率 $0.0045$，源侧 $\varepsilon_g\approx O(1)$，$n_g\varepsilon_g\gg\ln N$，归零为结构性结果（1136 §3）。

---

## 3. 带验证的跨代复合（Theorem 2）

协议：代 $g=1,\dots,G$，世界 $w_g$，状态 $\rho_0,\dots,\rho_G$，候选 $\tilde\rho_g$ 是 $D_{\le g}$ 的函数，每代用新鲜 $S_g$ 按 (D4) 接受/拒绝。假设 (A1) $S_g$ 独立于 $\tilde\rho_g$（因而不依赖 $D_{\le g}$）、跨代独立，$H_g$ 独立；(A2) $\Delta_g$ 良定义；(A3) 漂移 $\kappa_g=\sup_{\rho\in\mathcal{R}}\lvert R_{w_{g+1}}(\rho)-R_{w_g}(\rho)\rvert<\infty$（$\ell\in[0,1]$ 时 $\le\mathrm{TV}$；承接器族 $\rho\in\mathcal{R}$）。

**[Lemma 2]（sound 闸门）** 若 $\Delta_g<\delta$，则 $\mathbb{P}(\hat\Delta_g\ge\delta+c_{m_g})\le e^{-m_gc_{m_g}^2/2}=\alpha/G$。故以概率 $\ge1-\alpha$（对 $S_1,\dots,S_G$），所有 $g\in A$ 满足 $\Delta_g\ge\delta$。*证.* $d_i\in[-1,1]$ 极差 $2$、均值 $\Delta_g$；Hoeffding $\mathbb{P}(\hat\Delta_g-\Delta_g\ge t)\le e^{-m_gt^2/2}$，取 $t>c_{m_g}$；对 $G$ 代 union bound。∎

**[Theorem 2]（带验证的跨代复合）** 在 (A1)–(A3) 与 Lemma 2 下，以概率 $\ge1-\alpha$ 对所有代：
$$T_{g+1}\le T_g+2\kappa_g-\delta\,\mathbf{1}[g\in A],\qquad T_g:=R_{w_g}(\rho_{g-1});\tag{E7}$$
$$\boxed{\ T_{G+1}\le T_1+2\sum_{g=1}^G\kappa_g-\delta|A|\ },\qquad |A|\le\frac{T_1+2\sum_{g=1}^G\kappa_g-R_{\min}}{\delta}\ \ (R_{\min}:=\inf_{\rho\in\mathcal{R}}R_{w_{G+1}}(\rho)).\tag{E8}$$
*证.* $g\in A$：$R_{w_g}(\rho_g)\le R_{w_g}(\rho_{g-1})-\delta$；跨世界 $R_{w_{g+1}}(\rho_g)\le R_{w_g}(\rho_g)+\kappa_g\le R_{w_g}(\rho_{g-1})-\delta+\kappa_g\le R_{w_{g+1}}(\rho_{g-1})+2\kappa_g-\delta=T_g+2\kappa_g-\delta$。$g\notin A$：$\rho_g=\rho_{g-1}$，$T_{g+1}\le T_g+\kappa_g\le T_g+2\kappa_g$。求和并用 $T_{G+1}\ge R_{\min}$。∎

**[Corollary 2.1]（同世界：加性、复利、地板）** 设 $w_1=\dots=w_G$（$\kappa=0$）。
(a) 加性：$T_{G+1}\le T_1-\delta|A|$；全接受则累计降 $R_w(\rho_0)-R_w(\rho_G)\ge G\delta$（蕴含 $G\delta\le T_1-R_{\min}$；否则最多 $\lfloor(T_1-R_{\min})/\delta\rfloor$ 代被接受）。
(b) 几何复利：闸门改相对型（理想化相对检验：接受当 $\hat\Delta_g\ge\lambda\hat R_{S_g}(\rho_{g-1})+c_m$，认证 $R_w(\rho_g)\le(1-\lambda)R_w(\rho_{g-1})$；实现须另配 soundness 阈值）时，$|A|$ 代后 $R_w(\rho_G)\le(1-\lambda)^{|A|}R_w(\rho_0)$；全接受 $R_G\le(1-\lambda)^GR_0$。
(c) 地板/饱和：固定 $\delta>0$ 时一旦 $T_g-R_{\min}<\delta$ 无候选能被 sound 接受，正代次数 $\le(T_1-R_{\min})/\delta$；故「$G$ 代降 $\ge G\delta$」仅在 $G\delta\le T_1-R_{\min}$ 内成立，不能无限外推。

**[Corollary 2.2]（跨世界复合需 $\delta>2\kappa$；复利泄漏地板）** (i) $\kappa_g\equiv\kappa$ 且全接受时 (E8) 给 $T_{G+1}\le T_1-G(\delta-2\kappa)$：**对保证上界 (E8) 而言**，$\delta>2\kappa$ 是「每代可保证净推进 $>0$」的充要条件；**对实际实现的增益它只是充分条件**（$\delta\le2\kappa$ 不蕴含实际增益为零或负，因漂移未必取到最坏值）。若 $\delta\le2\kappa$，存在每代在自身世界都「真改进 $\ge\delta$」却在目标世界净增益 $\le0$ 的世界序列（$\delta_A$ 大而 $\kappa_{A\to B}$ 更大），即此时 (E8) 无法保证正推进。一般序列每代可保证推进 $\ge\delta-2\kappa_g$，需 $\delta>2\bar\kappa$（$\bar\kappa=\frac1G\sum\kappa_g$）。$\delta>2\kappa$ 即「验证边际压过两倍世界差异」的定量 T1/T2 条件（漏损来自候选与在位者各一次）。
(ii) 相对型：全接受且 $\kappa_g\equiv\kappa$ 时迭代 $T_{g+1}\le(1-\lambda)T_g+2\kappa$ 得 $T_{G+1}\le(1-\lambda)^GT_1+\frac{2\kappa}{\lambda}$：**渐近地板 $2\kappa/\lambda$**；要复利到零需 $\kappa=0$ 或 $\kappa_g$ 渐降（世界序列向稳定结构收敛）。
(iii) 对齐：C51 的 A 世界大正（$+915{,}474.89$，12/12）而 B 世界（$-50{,}443.00$，6/12）方向反转，与 $\delta_A\le2\kappa_{A\to B}$ 的符号结构一致；C50 跨世界 $446{,}808.85$ < 同世界新经验 $578{,}445.28$（比 $0.772$），与 $\delta-2\kappa<\delta$ 的漏损方向一致（仅量级/方向对应，非同一实验定量拟合）。

**[Corollary 2.3]（「后辈修改器更好」的跨代增益与充分条件）** 设 $M_{g-1},M_g$ 为父/后代修改器，$\Lambda=\{\tau_1,\dots,\tau_K\}$（$K\ge3$，不参与任何 $M$ 开发），同 $E_0$、同预算 $n$、同评价器。将 Theorem 2 逐点应用于「$M$ 在 $\tau_k$ 上产出的承接器」：若 $M_g$ 相对 $M_{g-1}$ 的改进在验证分布 $P_{\mathrm{val}}$（开发世界留出验证分布）上经 sound 闸门认证真增益 $\ge\delta$，且留出族平均漂移 $\bar\kappa_\Lambda:=\frac1K\sum_k\sup_{\rho\in\mathcal{R}}\lvert R_{\tau_k}(\rho)-R_{\mathrm{val}}(\rho)\rvert\le\kappa$（粗口径 $\le\mathrm{TV}(P_{\mathrm{val}},P_\Lambda)$），则 $\gamma_g\ge\delta-2\bar\kappa_\Lambda$（相对型 $\gamma_g\ge\lambda R_{M_{g-1}}(\Lambda)-2\bar\kappa_\Lambda$）。**充分条件**：
- **S1** $\delta>2\bar\kappa_\Lambda$（加统计 slack $\tau_{\mathrm{hol}}$，如 2 SE）；
- **S2** $K\ge3$ 留出族逐族 $\gamma_{g,k}\ge-2\bar\kappa_\Lambda$ 且 $\frac1K\sum_k\gamma_{g,k}>0$（13 G4 判据 2/3、14 C4）；
- **S3** 同起点/同信息/同预算/同评价器（13 G4 判据 1、14 D1–D9）；
- **S4** 非退化（排除类别先验/U=1/$a=0$ 伪增益，13 判据 3 的退化）；
- **S5** $\ge2$ 个相邻代 $\gamma_g>0$ 且非单次重排（13 G5a、14 §2）；
- **S6** 独立实现/独立夹具复现。
满足时 $\Gamma_G=\sum_{g\in A}\gamma_g\ge|A|(\delta-2\bar\kappa_\Lambda)$（相对型 $\Gamma_G\ge(1-(1-\lambda)^{|A|})R_{M_0}(\Lambda)-2|A|\bar\kappa_\Lambda$），称**验证过的复合谱系**。

**Remark（样本量-边际-$\alpha$ 三元组）** $c_m=\sqrt{2\ln(G/\alpha)/m}$：$G=10,\alpha=1/20$ 时 $m=200\Rightarrow c_m=0.2302$；$m=1000\Rightarrow0.1029$；要 $c_m\le\delta/2$ 且 $\delta=1/20$ 需 $m\ge2\ln(G/\alpha)/(\delta/2)^2=2\ln(200)/(0.025)^2\approx16{,}954.6$（即 $m\ge16{,}955$）。对比 1635 判据 4：其精确有限总体设计下 $m=200$ 区间 $[39/853,102/853]$ 含 $\delta=1/20$、需 $n\ge243/324$。两者不可直接比较，但同向：**边际 $\delta$ 小、代际 union bound 多、样本不足时，sound 闸门要么不成立、要么必须抬高 $\delta$ 或把样本加到远超 200**；1639 N2/N3 的卡点在本形式化中就是 (E8) 与 (E3) 的直接后果。

---

## 4. 无验证/无不变性：负迁移反例、归零与饱和（Proposition 3）

**[Proposition 3]**
**(a) 反例 1（T1 失效、无条件传递 $\Rightarrow$ 严格负迁移；精确有理数）** $N=2$，$\mathcal{H}=\{h_1,h_2\}$，$P_0=(1/2,1/2)$，$\ell\in\{0,1\}$。世界 A：$R_A(h_1)=0,R_A(h_2)=1$；世界 B：$R_B(h_1)=1,R_B(h_2)=0$。取 Gibbs 温度 $\beta=\ln2$（$e^{-\beta}=1/2$；一般 $q=e^{-\beta}\in(0,1)$）。A 上 $n=1$（损失确定，$\hat R_A=R_A$）：$Z=\frac12+\frac12\cdot\frac12=\frac34$，$\hat Q_A=(\frac23,\frac13)$。无条件传递 $P_B:=\hat Q_A$。B 上 1 样本：$Q_B(h_1)=\frac{(2/3)(1/2)}{(2/3)(1/2)+(1/3)\cdot1}=\frac12$，$\mathbb{E}_{Q_B}[R_B]=\frac12$。均匀基线：$Z=\frac14+\frac12=\frac34$，$Q^0_B(h_1)=\frac13$，$\mathbb{E}_{Q^0_B}[R_B]=\frac13$。继承使目标风险**增加 $1/2-1/3=1/6$**（增益 $-1/6$）。一般 $q$：继承风险恒 $1/2$，基线 $q/(1+q)$，$q<1$ 时负迁移；$\beta=1$ 时为 $1/2$ vs $1/(1+e)\approx0.2689$（$+0.2311$）。此例 $r_A\equiv0$，负迁移完全来自 T1 失效。∎

**(b) 反例 2（T1 成立、过拟合残差自身致负迁移；精确有理数）** 同一世界 $w$，$P_0$ 均匀；10 个等概率点：$h_1$ 仅点 1 错（$R_w(h_1)=1/10$），$h_2$ 点 2–6 错（$R_w(h_2)=1/2$）。样本 $D_g=\{7,8,9,1\}$（$n=4$）：$\hat R_g(h_1)=1/4$，$\hat R_g(h_2)=0$（样本让更差的 $h_2$ 看起来完美）。$\beta=\ln2$：$\hat Q_g(h_2)/\hat Q_g(h_1)=\exp(-\beta n(\hat R_g(h_2)-\hat R_g(h_1)))=e^{4\ln2\cdot(1/4)}=2$，故 $\hat Q_g=(\frac13,\frac23)$。下一代直接继承（$n_{g+1}=0$ 或先验即预测）：
$$\mathbb{E}_{\hat Q_g}[R_w]=\tfrac13\cdot\tfrac1{10}+\tfrac23\cdot\tfrac12=\tfrac{11}{30},\qquad \mathbb{E}_{P_0}[R_w]=\tfrac12\cdot\tfrac1{10}+\tfrac12\cdot\tfrac12=\tfrac3{10}=\tfrac9{30},$$
增加 $2/30=1/15$。纯**过拟合残差**（$r_g(h_2)=-1/2<0$）进入先验即负知识；即使 T1 成立，非稳定结构的小样本残差传递也会造成伤害（下一代替换新样本会纠正，但先验污染在 $n_{g+1}$ 小/预算紧时仍付代价）。∎

**(c) 结构性归零（T1/T2 失效）** 由 (E6)：若 $\min_{h\in G_{g+1}(\nu)}\varepsilon_g(h)\ge\Delta>2\beta_g$ 且 $n_g(\Delta-2\beta_g)-\ln(1/Q_g(h_g^-))\to+\infty$（或 $Q_g(h_g^-)\ge q_0>0$ 下只需 $n_g(\Delta-2\beta_g)\to\infty$），则 $P_{g+1}(G_{g+1}(\nu))\le\frac{1}{Q_g(h_g^-)}e^{-n_g(\Delta-2\beta_g)}\to0$；每个好假设 KL 价格 $\ge n_g(\Delta-2\beta_g)-\ln(1/Q_g(h_g^-))$，最终超过 $\ln(1/P_0)$（$P_0$ 均匀时为 $\ln N$），继承保证增益 $\le0$。若继承包弃权/回退不施加影响，下游=基线：**归零而非负**。D3B：$\Delta$ 量级由目标骨架采样概率 $0.1/22\approx0.0045$ 与源骨架 $(4,3,0)$ 的 $0.9$ 质量差给出，预期 $D\to0$ 不为负，与 $D=1/80=0.0125$、CI $[-0.0292,0.0542]$ 含 0、判词 \`D3B_跨世界为零_格级\` 相符。∎

**(d) 无验证/无不变性的上界与饱和**
- 饱和上界：由 (E8)，$|A|\le(T_1+2\sum\kappa_g-R_{\min})/\delta$；同世界 $\kappa=0,R_{\min}=0$ 时 $|A|\le T_1/\delta$。$T_g-R_{\min}<\delta$ 时无候选能过 sound 闸门→**饱和**；相对型渐近地板 $2\kappa/\lambda$ 同样封顶。
- 无闸门不保证正增益：若接受规则不 sound（$\alpha$ 形同 1，或用训练损失 EMA 惊讶冒充留出证书），(a)(b) 反例即可出现在某世界序列上：源世界「看起来改进」却在目标世界使期望风险升 $1/6$（或 $1/15$）。若候选只在同一有限样本上拟合，$\hat R_g$ 可降至 $0$ 而 $R_g$ 不降甚至升；随代数增加先验集中到 $\arg\min\hat R$，不产生新知识。
- 共同常参/零 regime gap：若存在公共最优常数 $\theta^*$ 使各 regime 最优参数不分离（oracle gap $=0$），任何状态自适应修改的期望增益为 $0$（有限样本噪声下 $\le0$）——BRIEF §1 制度冲突判据的形式化：**无 regime 分离且无可验证边际，就无正增益谱系 RSI**。
- 有限候选/表示耗尽：若候选类有限且真增益 $\ge\delta$ 的候选耗尽（或族外表示无法拟合），之后接受概率 $0$，增益 $=0$：**饱和/有界（BOUNDED）而非负**。∎

### 4.1 与 13/14/04 锚点对照 — [Empirical fit]

| 锚点 | 读数 | 形式对象 | 解释/预测 |
|---|---|---|---|
| 13 1055 C50 | $\Delta_{\rm cross}=446{,}808.85$（11/12，下界 $254{,}393.43>0$）；$\Delta_{\rm sameB}=578{,}445.28$（12/12） | $0<2\kappa<\delta$ | 正但衰减；比值 $0.772$ 与 $\delta-2\kappa<\delta$ 同向 |
| 13 1058 C51 | B 主 $-50{,}443.00\le0$（6/12 正）；配对 A $+915{,}474.89$（12/12 正） | $\delta_A\le2\kappa_{A\to B}$ | 方向反转；源世界真改进不保证目标净增益；$sd=269{,}228.32$ 大 |
| 13 1061 C52 | B$'$=W5 均值 $+210{,}535.38$，下界 $-45{,}255.07\le0$（8/12） | 情形 (III)：$0<\delta_{\rm net}<$噪声 | 方向仅；期望方向正但单代不可靠，需更多验证/更小 $\kappa$ |
| 13 0956/1136 D3B | $D=1/80=0.0125$，CI $[-0.0292,0.0542]$；目标骨架概率 $0.1/22\approx0.0045$；T1/T2/T3 不满足 | $\varepsilon_g\approx O(1)$、$n_g\varepsilon_g\gg\ln N$ | 结构性归零（非负、非效应量巧合）；目标好集质量指数小；无 apply 时=基线 |
| 13 1635 判据 3 | raw 3/12、min 0/12、留出非退化 0/12；胜出全退化（held_benign=False，9/9 格 $a=0$；U=1 空洞） | raw 指标差 $\neq$ 真增益 $\Delta$ | $\gamma_1>0$ 未立；接受退化臂即闸门 unsound；与 (b) 过拟合负迁移同型 |
| 13 1635 判据 4 | 区间 $[39/853,102/853]$ 含 $\delta=1/20$；需 $n\ge243/324$ | 闸门 slack $c_m$ 与 $n$ | 通用 Hoeffding：$m=200\Rightarrow c_m=0.2302$；$\delta$ 小/代多/样本少则 sound 认证不可达（1639 N2） |
| 13 1635 判据 5 | 唯一真分账 OPEN；MG-exchange strict $-3/8$、全 9 $-58/225$（正 3/9） | 3×3 夹具 $\gamma_{\rm mod}<0$ | 该夹具后代修改器不优于父代，无 compounding；未满足 S5 |
| 13 1634 判据 2 | 盘上 $L3$ 族 $=0$（14 sachs 同实验），无非同实验 $\ge3$ 留出族 | $K<3$，无法估 $\bar\kappa_\Lambda$ | P3/P6 UNTESTABLE；与 1639 N3 同向 |
| 13 G4/L4（00_CHARTER、02_ROADMAP） | 五判据 5/5 \`DEVICE_READY_SCOPED\`、0 MET | $\gamma_1>0$ 检验 + (S1)–(S6) | G4 五条分别对应 P5/S3、$K\ge3$、非退化、P1+统计、分账；0 MET 即 $\gamma_1>0$ 未立 |
| 13 G5a/G5（00_CHARTER_B） | 至少两代修改能力增长、非单次重排、非不下降 | compounding（Def 5） | 单代正 $\neq$ compounding；需 $\ge2$ 连续正代且结构变化 |
| 14 C4（0015） | 两代总差 $+10.0$（offset 10→0；affine/quadratic 0）；仅一次声明式 tie-break；3 未见世界 | 一个正 $\gamma_1=10.0$ 步 | 限定跨代承接正增益，尚未 compounding |
| 14 C5（0020） | G1 后 G2/G3 全 0，\`C5_SATURATED_AFTER_G1\` | $T_1-R_{\min}=0<\delta$（地板） | 饱和：三世界到地板 0，无候选有 $\ge\delta$ 真增益；预测必然停止，非失败 |
| 14 C6/C7-2/C8-2（0033/0036/0038） | 族外增益全 0：C6 三世界 0；C7-2 三世界 0；C8-2 交叉 18 格+统一族外 9 格全 0；\`GENERALIZATION_BOUNDED\`（弃权回退） | 族外 T1 失效/$\kappa$ 大→拒收或弃权 | 有界零（非负）；符合 (c)(d)；不外推开放域 |
| 04 rsi_probe | 惊讶→lr（1–4）/遗忘门（5）被恒定 $\mathrm{lr}=2\times10^{-3}$ 全面击败；信号能检测切换但无独立增益；probe 4b 恒定 lr 越高越好 | 无 sound 留出闸门；公共最优常数（oracle gap=0） | 无验证不保证正增益 + 零 regime gap $\Rightarrow$ 自适应 $\le0$；训练惊讶不是留出证书 |
| 04 rescue/REPORT | 等算力/参数匹配下 CGL 不优于卷积/GL-A（3.6% 靠 $3.3\times$ 算力）；rescue 终止 | 未经同预算验证的「机制收益」不成立 | S3 同预算控制缺失时表观增益可被算力解释 |

---

## 5. 谱系 RSI 判据（Conjecture）与可预注册形式

**[Conjecture 4.1]（谱系/群体 RSI 判据）** 存在世界序列 $\{w_g\}$ 与初始包 $E_0$，使一个谱系同时满足 P1–P6，且其累计跨代增益严格大于「无继承基线」与「无闸门直接传递（$\mathcal{O}=\mathrm{id}$）」两对照。本文不声称任何实有系统已实现；这是「广义 RSI 是谱系/群体之间的、个体过拟合经后辈继承成为先验/知识」的可检验版本。

**输入（预注册冻结）**：$\{w_g\}_{g=1}^G$；$n_g,m_g,H_g$（独立于 $D_{\le g},S_g$）；$Q_1=P_0$；修改器类 $\mathcal{M}$；传递/压缩规则 $\mathcal{O}$；闸门 $V=(\delta,\alpha)$；留出族 $\Lambda=\{\tau_1,\dots,\tau_K\}$（$K\ge3$，不参与开发）；预算与评价器。**对照臂**：B0 无继承（$P_0$，同 $n$）；B1 父代；B2 无闸门传递（$\mathcal{O}=\mathrm{id}$ 全接受）；B3 世界序列置换/乱序；B4 同预算/同候选可见性（13 G4 判据 1、14 D1–D9）。

**判据（全满足才称 verified lineage RSI）**：
- **P1 每代 sound 验证**：每个 $g\in A$ 的真增益 $\Delta_g\ge\delta$ 由 $V$ 认证：对真增益 $<\delta$ 的纯零候选，校准集假阳性 $\le\alpha/G$；独立第二验证样本复算一致；独立实现复现。
- **P2 跨世界重叠**：预注册估计 $\hat\kappa_g$（留出世界 TV 或 $\sup_h|R_{w_g}-R_{w_{g+1}}|$）满足 $\delta>2\hat\kappa_g+\tau_{\mathrm{hol}}$（$\tau_{\mathrm{hol}}$ 如 2 SE）至少两代相邻；否则判 T2 不满足/不可测。
- **P3 非平凡多代复合**：至少两代相邻 $g$ 在留出族上 $\gamma_g\ge\delta-2\bar\kappa_\Lambda>0$（或配对 95% 区间下界 $>0$）；逐族差非负、总差为正；非固定候选集单次重排；$K\ge3$ 且留出族未参与开发。
- **P4 累计下界**：实测 $\Gamma_G\ge|A|(\delta-2\bar\kappa_\Lambda)$（加性）或 $R_{\Lambda,M_G}\le(1-\lambda)^{|A|}R_{\Lambda,M_0}+2\bar\kappa_\Lambda/\lambda$（相对型），且超过 B0/B1 统计误差、显著大于初始-基线差。
- **P5 非退化与对照必要性**：通过 B0–B4；增益不能由类别先验、U=1、$a=0$ 退化、更多探针/预算/可见信息或算力解释（13 判据 3/5、14 D1–D9、04 同算力）。
- **P6 独立复现**：独立实现、独立夹具（同元分布新世界）重复判词。

**必败条件**：**F1** 零候选校准假阳性 $>\alpha/G$（unsound）或 $|A|=0$ 或第二验证不一致；**F2** $\delta\le2\hat\kappa_g$ 却宣称 $\Gamma_G>0$（重测 $\hat\kappa$/判泄漏），或 $\delta>2\hat\kappa$ 而连续 $\ge2$ 代 $\Gamma_G\le0$（反驳 Cor 2.3 充分性，须查隐藏漂移/噪声/实现）；**F3** $\gamma_g>0$ 仅一代，或胜出全退化/空集/类别先验（如 13 判据 3 的 9/9 格 $a=0$、U=1 197/200）；**F4** 连续 $\ge2$ 代在 sound 接受且 $\delta>2\bar\kappa_\Lambda$ 下测得 $\gamma_g\le0$（留出族）；**F5** 增益在独立夹具/同预算/同信息/乱序对照下消失或被算力解释（04 rescue 教训）。

**对齐**：13 G4 判据 1–5 $\leftrightarrow$ P5/S3、P3($K\ge3$)、P3($\gamma_1>0$)+P5、P1+P2($\tau$)+P6、P3+P4；13 G5a $\leftrightarrow$ P3「$\ge2$ 相邻正代+结构变化」；14 C4 $\leftrightarrow$ P3（$\gamma_1>0$，同 $E_0$/同预算/未见族）；14 C6–C8 $\leftrightarrow$ P2/F2（族外 $\hat\kappa_\Lambda$ 大）；13 D3B/C51/C52 $\leftrightarrow$ F2 与 Prop 3。

**现状裁定（诚实）**：按此判据**当前 13/14 无谱系达到 P1–P6**：13 为 5/5 \`DEVICE_READY_SCOPED\`、0 MET（$\gamma_1>0$ 未立；判据 2/4/5 各有数据/样本/口径障碍）；14 C4 是两代、3 世界、单族限定正 $+10.0$（仅一步）；C5 从 G1 饱和；C6–C8 族外全 0。Conjecture 4.1 **OPEN**：已有读数支持其**必要性**（无闸门/无 T1-T2 $\Rightarrow$ 增益 $\le0$ 或归零：D3B、C51、C52、14 族外、04 probe），支持**充分性方向**的是 C50 与 14 C4 的限定正步。最小可预注册路径：13 的 N3/N4/N5 + 14 的 C9-0（新表示须源自族外失败形状）；先在 $\ge3$ 个留出族测 $\hat\kappa_\Lambda$ 与 $\gamma_g$，再判 $\delta>2\bar\kappa_\Lambda$ 与 $\ge2$ 正代。Conjecture 4.1 是经验存在性断言，不能被 Theorem 1/2 的界直接推出。

**[Proposition 4.2]（个体的偶然与谱系的累积）** 设 $Q_1=P_0$ 均匀，$r_1(h^\dagger)$ 抽样分布关于 $0$ 对称/有界差分。
(i) 第 1 代单独传递时 $\ln(1/Q_1)=\ln(1/P_0)=\ln N$ 相消，(C) 需 $r_1(h^\dagger)<-\varepsilon_1(h^\dagger)-\beta_1$；由 Hoeffding，$\mathbb{P}\le e^{-2n_1(\varepsilon_1+\beta_1)^2}$，随 $n_1$ 指数小。故**无继承先验的个体**其单代残差几乎必然不是下一世界正知识；「个体变强」不能仅凭单代残差读出。
(ii) 若前代经 sound 闸门已积累 $Q_g(h^\dagger)\ge\rho/N$（$\rho>1$），则 (C-worst) 只需 $n_g(2\kappa+\nu+2\beta_g)<\ln\rho$；$\kappa\approx0$ 且 $\rho$ 足够大时即使 $r_g(h^\dagger)$ 为正噪声也保持正保证。**个体的过拟合本身不产生知识；是谱系先验质量 + 验证闸门把个体偶然残差筛成/排除为知识**——改进的载体是可继承的 $E_g$，而非单代参数更新。∎

---

## 6. 假设、局限与可失败条件

**假设**：(1) 有限 $\mathcal{H}$（$N<\infty$）、$\ell\in[0,1]$（连续 $\mathcal{H}$ 用覆盖数/MDL 替代 $\ln N$；无界损失需截断/Bernstein）；(2) $D_g,S_g,H_g$ 相互独立且与候选构造历史独立（A1；复用/泄漏破坏 soundness 与 PAC-Bayes）；(3) 后验为 Gibbs 形式（确定性学习器需分布化/覆盖，$\ln N$ 换复杂度项，倾斜恒等式不直接成立）；(4) 世界漂移用同一 $\mathcal{H}$ 上的风险差 $\kappa_g$（世界改变 $\mathcal{H}$ 时取并集，$\kappa$ 可能退化为 $1$）；(5) 闸门参数预注册，多候选 union bound，自适应阈值需额外复杂度惩罚；(6) 留出族 $K\ge3$ 且 $\bar\kappa_\Lambda$ 可估计，否则 Cor 2.3 不可用（UNTESTABLE）。

**局限**：(1) (C)/(C-worst) 是界层面的**充分非必要**条件，偏保守（$Q_g$ 集中时界可能远松于真值）；「(C) 不成立」不能读作「必无正迁移」，只读作「保证不优于无继承」。(2) PAC-Bayes 的 $B(n,\alpha)$ 对中等 $n$ 偏松；用 kl 形式/经验 Bernstein 可收紧，不改 KL 价格+样本+重叠的三元结构。(3) $\kappa_g$ 不能从源数据估，须由验证世界/留出族估计；T1/T2 结构判断对应把 $\kappa$ 视为先验参数；D3B 的 $0.0045$ 是支持质量机制量，不能由 $D=0.0125$ 反推。(4) 只覆盖期望留出风险/泛化维度，不含因果识别正确性（L1–L3）、安全/回滚（L3）、描述长度（G5b）与探针成本/弃权率（14 §2）。(5) 复利到零需 $\kappa$ 渐降或 $\delta>2\kappa$；持续漂移只允许有界增益（地板 $2\kappa/\lambda$），与 14 族外/13 跨世界 0 增益同型。(6) 04 rsi_probe 只否定「标量 lr/遗忘门+惊讶信号、无 sound 留出闸门」这条线，不否定 Theorem 2 的 sound 闸门版；按 BRIEF 制度冲突判据，该实现中恒定 $\mathrm{lr}=2\times10^{-3}$ 为共同最优（oracle gap 0），其 $\le0$ 与 §4(d) 一致，但不构成对带验证谱系 RSI 的反例。(7) 未跑新实验；数值为只读引用或精确手算/脚本验算；机检由研究组 E 的 \`src/lineage_check.py\` 负责（建议纳入 §4(a)(b) 的精确有理反例与 (E4)(E8) 常数检查）。

**可失败条件**：① 发现 sound 闸门（假阳性 $\le\alpha/G$、独立验证）下 $\delta>2\bar\kappa_\Lambda$ 且 $\ge2$ 个正代的谱系却实测 $\gamma_g\le0$ 连续 $\ge2$ 代 → 否定 Cor 2.3/Theorem 2 充分性（或暴露隐藏漂移）；② 无闸门/无 T1-T2 的谱系在预注册留出族稳定 $\Gamma_G>0$ 且过 B0–B4 → 否定 Prop 3 的「必要性」读法（注意 Prop 3 只断言存在反例与上界，不断言所有无闸门必负）；③ 实有系统单代 $\gamma_1>0$ 即可靠复利（$>2$ 代）而 $\kappa$ 未被验证 → 说明 $\kappa$ 充分条件过强，需更细的逐假设重叠；④ 若 13 的 G4 判据 2/4/5 在新口径下全部 MET 且 $\gamma_1>0$ 与 $\ge2$ 正代同时成立（P1–P6 全满足）→ 给 Conjecture 4.1 首个经验支持；若按 1639 N1–N5 仍无一代 $\gamma_1>0$，则「谱系 RSI 在可预见夹具类不可达」的悲观分支增强（但存在性猜想不被证伪，可能需换表示/世界族）。

---

## 7. 内部依据索引（只读，未改）

- \`BRIEF.md\`；13：\`docs/1055\`（C50）、\`1058\`（C51）、\`1061\`（C52）、\`0956\`（D3b）、\`1136\`（D3B transportability 标注）、\`1418\`（TransportSpec/三值分支）、\`1634\`（判据 2/5）、\`1635\`（G4 五判据 v3）、\`1639\`（N1–N5）、\`00_CHARTER.md\`、\`00_CHARTER_B.md\`（G5a/G5b）、\`02_ROADMAP.md\`（G4/L4）。
- 14：\`00_CHARTER.md\`、\`PROGRESS.md\`、\`docs/0015\`（C4）、\`docs/0020\`（C5）、\`docs/0038\`（C8）；04：\`rsi_probe/README.md\`（probe 1–5）、\`rescue/REPORT.md\`。

---

## 8. 修订记录（V1 审稿后，2026-12-25）

依据 \`06_review_abc.md\` §3（C1–C6）与 §4（跨笔记符号冲突）逐条修订；**只改本文件**，未动 \`06_review_abc.md\`、01/02、13/14/04。

| 审稿项 | 修订前 | 修订后（位置） |
|---|---|---|
| C1 | Prop 1.4(II) 与 Prop 3(c) 的条件为 $n_g(\Delta-2\beta_g)\to\infty$；KL 价格写作 $\ge n_g(\Delta-2\beta_g)+O(\ln N)$；$P_{g+1}(G)\le\frac{N}{Q_g(h_g^-)}e^{-\cdots}$ | 条件改为 $n_g(\Delta-2\beta_g)-\ln(1/Q_g(h_g^-))\to+\infty$（或显式 $Q_g(h_g^-)\ge q_0>0$ 时只需 $n_g(\Delta-2\beta_g)\to\infty$，余项 $O(\ln(N/q_0))$）；KL 价格下界为 $n_g(\Delta-2\beta_g)+\ln\frac{Q_g(h_g^-)}{Q_g(h^\dagger)}\ge n_g(\Delta-2\beta_g)-\ln(1/Q_g(h_g^-))$；$P_{g+1}(G)\le\frac{1}{Q_g(h_g^-)}e^{-n_g(\Delta-2\beta_g)}\to0$。见 §2 Prop 1.4(II)、§4 Prop 3(c) |
| C2 | Cor 2.2(i) 称 $\delta>2\kappa$ 为「每代净推进为正的充分必要条件（最坏情形）」 | 改为：对保证上界 (E8) 是充要条件；对实际实现增益仅充分（$\delta\le2\kappa$ 不蕴含实际增益 $\le0$）。见 §3 Cor 2.2(i) |
| C3 | $m\ge2\ln(400)/(0.025)^2\approx16{,}955$ 与 $\ln(G/\alpha)=\ln200$ 不自洽 | 改为 $m\ge2\ln(G/\alpha)/(\delta/2)^2=2\ln(200)/(0.025)^2\approx16{,}954.6$（$m\ge16{,}955$）。见 §3 Remark |
| C4 | Prop 1.4(III)「成立概率约 $1/2$」无前提地写在 [Proposition] 内 | 引入阈值 $t:=\frac1{n_g}\ln(NQ_g(h^\dagger))-\varepsilon_g(h^\dagger)-\beta_g$，仅 $t\approx0$ 时概率约 $1/2$ 并标 **[Heuristic]**（分布关于 0 对称且 $t=0$ 时严格 $1/2$）；$t\gtrless0$ 时指数偏离（尾界 $e^{-2n_gt^2}$ 型）。见 §2 Prop 1.4(III) |
| C5 | 「$\kappa_g$ 小 $\leftrightarrow$ T1」写作等价 | 明写 $\kappa_g$ 是 T1/T2 的**合并代理（充分不必要）**，不与 01 事件质量版、02 全局密度比版 T2 等价；本文定理只在自己的量化下成立。见 §2 Remark |
| C6 | (E1)(E2) 未注 $n_{g+1}\ge1$；$\sup_\rho/\inf_\rho$ 与承接器 $\rho_g$ 共用 $\rho$ | (E2) 后加注：$n_{g+1}\ge1$；$n_{g+1}=0$ 退化为先验即预测（Prop 3(b)）。引入承接器/策略族 $\mathcal{R}$，§3 (A3)、§0 表、(E8)、Cor 2.3 的 sup/inf 改为 $\rho\in\mathcal{R}$。见 §2 注、§0 表、§3 |
| §4 符号冲突 | 03 与 01/02 的 $\varepsilon,\eta,\kappa,\gamma_g,\delta,m,\pi,L,r,\tau$ 重名 | §0 新增「符号归属表」，逐一标明 01/02/03 三义与本文处理（只改本文口径）；P2 的统计 slack 改记 $\tau_{\mathrm{hol}}$；并附 T1/T2/T3 口径说明 |
| 自查（压缩后残留） | §0 表标签引用为压缩前编号（$r_g$ D3、$P_{g+1}$ D5、$\beta_g$ E5、闸门 D6、$T_g$ E8、$\gamma_g/\Gamma_G$ D7–D8） | 同步改为现行编号：(D2)/(D3)/(E4)/(D4)/(E7)/(D5) |
| N-C1 / N-C2（V2 复审 08） | §6(7) 旧标签「(E5)(E8) 常数检查」；§0 符号归属表对 02 的引用仍写 $H_t^\eta$ 与 $\kappa=\ln(1/\pi_E(H_t^\eta))$ | §6(7) 改为「(E4)(E8) 常数检查」（(E4) 为 $\beta_g$ 半径、(E8) 为 $\lvert A\rvert$ 上界）；§0 表 $\eta$ 行与 $\kappa$ 行按 02 本轮改名同步为 $H_t^\nu$ 与 $\kappa_{\mathrm{cov}}$（并注明 $\nu$ 两侧同为风险松弛） |

**修订后仍存风险（诚实登记）**：
1. 符号冲突是跨笔记问题：03 只在 §0 声明归属与本文口径；01 的 $\gamma_g,\tau,\varepsilon$ 与 02 的 $\delta,\kappa,\varepsilon$ 的改名需 01/02 作者或汇总统一，本次未改他文。
2. C4 的临界概率仍是启发式（已标 [Heuristic]）；$r_g(h^\dagger)$ 对称性的可检验前提未在正文展开，仅有「对称且 $t=0$ 严格 $1/2$」的条件式。
3. C1 的新条件在 $Q_g(h_g^-)$ 很小时更强（多代倾斜后源最优原子的先验质量可指数小）；正文已写出该条件，但主表锚点（D3B 等）未按此更强条件逐数字重算（仍作为方向/机制一致而非定量实例）。
4. 本次修订未改任何数值锚点读数，也未重做精确 Fraction 机检；机检建议（§6(7)）仍由研究组 E 的脚本负责。
