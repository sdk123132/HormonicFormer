# -*- coding: utf-8 -*-
"""cross_world_rsi 机检（V2 修订）：精确、确定性、纯标准库（fractions.Fraction）。

本模块的检验边界（按 V2 验收报告 §6–§8 修订后如实声明）：

  [真正检验的形式命题的小世界实例]
  1. A 的 Theorem 1（T2 失效零迁移上界 G <= 1/2*L*(m*eps^1)）与 Corollary 1'：
     对称与非对称目标类的有限穷举/闭式；标注 G_max = tau/4 与 eps=0 时 G = 0 全部是世界对称性等式。
  2. A 的 Theorem 2（T1 失效负界）：恒等式 Reg = sum_x P_X |1-2p_t| 1{D}、边际下界 2*gamma*theta（含紧例）、
     无边际时 TV 不给正下界的反例、符号一致 (N1) 时 Reg = 0、Reg <= 2*TV。
  3. 02 引理 1(a)(c) 与定理 1(1)(2)(3) 的有限实例（density-ratio 界 R_t <= C R_S、TV 界 |R_t-R_S| <= TV）。
  4. 02 命题 3(b) 的证书边际代数等价 M_B > 0 <=> eps_B > r_S/b0（显式 b0=41/100, r_S=2333/8020）。
  5. A 的 Proposition 3 / 3'：有限二 regime 决策的逐路径全规则枚举、T=2 策略枚举、延迟信号、二次损失。
  6. 02 猜想 1（世界距离单调 ⇒ 真实 Delta 符号翻转）的有限精确实例 lambda* = 1592/425（n=0）。

  [自洽玩具（不是上述任何定理的证明/实例）]
  7. 谱系"接受闸门收益玩具"（k=4 二项符号检验、delta=1/2）：自洽计算 E[Gamma]、饱和与成本阈值。
     它不检验 03 的定理 2 (E7)/(E8)、不检验 03 Lemma 2 的 soundness（03 的 D4 闸门余量 c_4>7/5、
     delta+c_4 > 1 = 本玩具真包增益 => 用 D4 一个真包都不会被接受，见 d4_margin_facts）、
     也不检验 03 Def 5 的 gamma_g。假阳性 alpha=13/256。
  8. 精确二项并界（"PAC-Bayes 式"）：自洽精确并集界 R_Gibbs(P) <= Rhat_Gibbs(P) + eta_max，
     不是 02 引理 2 / 定理 2 的 ln/sqrt 型 PAC-Bayes 界，不含 KL 节省；n<=4 时 eta_max >= 3/4 界平凡，
     n=8 时 eta_max=1/2、n=16 时 eta_max=5/16、P(E)=0.9801<1（此时非平凡）。
  9. 自洽 transport-prior 界 R_t(Gibbs P) <= C*(max w/Z)*R_S(Gibbs Q)：由 02 引理 1(c) 两次导出，
     02 无逐字同式。

  [未做]
  02 引理 2 / 定理 2 / 推论 2.1 / 命题 2.2 / 命题 4 / 命题 5（含 kappa_cov）；
  03 定理 1 / 命题 1.4 / Prop 4.2 / 命题 3(a)(b) / Def 5。

约定：所有概率、风险、增益均为 Fraction 精确值；所有枚举均为确定性的有限穷举、计数向量聚合或闭式求和；
本模块不含任何外部依赖、也无可变环境输入。
"""

from fractions import Fraction
from math import comb, factorial
from pathlib import Path
import json

F = Fraction


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------

def fstr(x):
    x = F(x)
    if x.denominator == 1:
        return str(x.numerator)
    return "{}/{}".format(x.numerator, x.denominator)


MAX_EXACT_BITS = 4096     # 超过则以 exact=None + approx + 位长 记录（仅 n=16 的 Gibbs 均值触发；比较均在 check 内精确完成）


def fjson(x):
    x = F(x)
    approx = round(float(x), 12)
    nbits = x.numerator.bit_length()
    dbits = x.denominator.bit_length()
    if max(nbits, dbits) > MAX_EXACT_BITS:
        return {"exact": None, "approx": approx, "exact_omitted_bits": max(nbits, dbits)}
    return {"exact": fstr(x), "approx": approx}


def jmap(d):
    return {str(k): fjson(v) for k, v in d.items()}


class Checks(object):
    def __init__(self):
        self.items = []

    def check(self, name, passed, detail=""):
        ok = bool(passed)
        self.items.append({"name": name, "passed": ok, "detail": detail})
        return ok

    def all_passed(self):
        return all(it["passed"] for it in self.items)


def dist_product(single, m):
    """单坐标分布 -> m 重乘积分布（仅保留非零项，键为 m 元组）。"""
    out = {(): F(1)}
    for _ in range(m):
        nxt = {}
        for k, v in out.items():
            for z, p in single.items():
                if p:
                    nk = k + (z,)
                    nxt[nk] = nxt.get(nk, F(0)) + v * p
        out = nxt
    return out


def dist_tv(p, q):
    keys = set(p) | set(q)
    return sum(abs(p.get(k, F(0)) - q.get(k, F(0))) for k in keys) / 2


def pushforward(dist, fn):
    out = {}
    for k, v in dist.items():
        nk = fn(k)
        out[nk] = out.get(nk, F(0)) + v
    return out


# ===========================================================================
# 1. 零迁移（A 的 Theorem 1 / Corollary 1'）：T2 失效小世界
# ===========================================================================
#
# Z = {z0,z1,z2,z3}；标签 y(z0)=y(z1)=0, y(z2)=y(z3)=1；0-1 损失 L=1。
# 假设类 H = {h0 (恒 0), h1 (恒 1)}。
# 目标关键事件 A = {z2, z3}；A^c = {z0, z1}。
# 源世界（两情形共享 A^c 上的分布）:
#   P_S^0 = (1-eps, 0, eps, 0),  P_S^1 = (1-eps, 0, 0, eps)   （在 A^c 上一致，P_S^i(A)=eps）
# 对称目标歧义类:
#   P_t^0 = (3/4, 0, 1/4, 0)  -> R(h0)=1/4, R(h1)=3/4（最优 h0）
#   P_t^1 = (1/4, 0, 0, 3/4)  -> R(h0)=3/4, R(h1)=1/4（最优 h1）
#   => R_{t0}(h)+R_{t1}(h)=1 对一切 h（世界对称性等式，不是 Theorem 1 的一般内容）。
# 非对称目标歧义类（稳健性检查，见 asymmetric_target_class）:
#   P_t^0 = (3/4, 0, 1/4, 0) -> R=(1/4, 3/4);  P_t^1 = (1/10, 0, 0, 9/10) -> R=(9/10, 1/10)
#   => V_mm = min_p 1/2 [R_{t0}(p)+R_{t1}(p)] = 17/40（p=1 取到）。
# n=0 时歧义类上的 minimax 无遗产基线值 V_mm：对称 1/2，非对称 17/40；
# n=1 时（对称类）minimax 基线为跟随目标样本标签 g(y)=y，V_mm = 3/8。
#
# 表的 tau 列 = TV(L_0, L_1)，其中 L_i 为 E=D_S（全样本）的分布；
# 对一般的 E=F(D_S)，Theorem 1 用 tau_E = TV(L_0^E, L_1^E) <= tau（数据处理）。
# ===========================================================================

ZT_POINTS = ("z0", "z1", "z2", "z3")
ZT_LABEL = {"z0": 0, "z1": 0, "z2": 1, "z3": 1}
ZT_HYP = ("h0", "h1")            # h0 恒预测 0；h1 恒预测 1
ZT_L = F(1)                      # 损失上界 L
ZT_SYM_ORDER = 16                # 承接器/混合参数的精确有理网格分母


def zt_risk(world, h):
    pred = 0 if h == "h0" else 1
    return sum(world[z] for z in ZT_POINTS if pred != ZT_LABEL[z])


def zt_source_worlds(eps):
    eps = F(eps)
    p0 = {"z0": 1 - eps, "z1": F(0), "z2": eps, "z3": F(0)}
    p1 = {"z0": 1 - eps, "z1": F(0), "z2": F(0), "z3": eps}
    return p0, p1


def zt_target_worlds():
    t0 = {"z0": F(3, 4), "z1": F(0), "z2": F(1, 4), "z3": F(0)}
    t1 = {"z0": F(1, 4), "z1": F(0), "z2": F(0), "z3": F(3, 4)}
    return t0, t1


def zt_target_worlds_asym():
    """非对称目标类：R_{t0}=(1/4,3/4), R_{t1}=(9/10,1/10)，R_{t0}+R_{t1} != 1。"""
    t0 = {"z0": F(3, 4), "z1": F(0), "z2": F(1, 4), "z3": F(0)}
    t1 = {"z0": F(1, 10), "z1": F(0), "z2": F(0), "z3": F(9, 10)}
    return t0, t1


def zt_universe(m):
    out = [()]
    for _ in range(m):
        out = [t + (z,) for t in out for z in ZT_POINTS]
    return out


def receiver_gain_table(base0, base1, cells, r0, r1):
    """对全部确定性承接器 rho: cell -> {h0, h1} 做精确 DP 枚举。

    cells: [(a0, a1)] 每个可观测单元在情形 0/1 下的联合概率；
    r0=(R_t0(h0), R_t0(h1)), r1=(R_t1(h0), R_t1(h1))；
    base_i = 情形 i 下 minimax 无遗产基线的期望风险。
    G(rho) = (base0+base1)/2 - 1/2 * sum_cell [a0*R_t0(h) + a1*R_t1(h)]。
    返回 {G: 承接器个数}（键为 Fraction），总计数 = 2^{len(cells)}。
    """
    dp = {F(0): 1}
    for a0, a1 in cells:
        v0 = a0 * r0[0] + a1 * r1[0]
        v1 = a0 * r0[1] + a1 * r1[1]
        nxt = {}
        for s, c in dp.items():
            k0 = s + v0
            nxt[k0] = nxt.get(k0, 0) + c
            k1 = s + v1
            nxt[k1] = nxt.get(k1, 0) + c
        dp = nxt
    out = {}
    for s, c in dp.items():
        g = (base0 + base1) / 2 - s / 2
        out[g] = out.get(g, 0) + c
    return out


def receiver_gain_max_closed(base0, base1, cells, r0, r1):
    """闭式：逐 cell 取较优假设的最优增益（对确定性承接器；随机化不改进）。"""
    smin = F(0)
    smax = F(0)
    for a0, a1 in cells:
        v0 = a0 * r0[0] + a1 * r1[0]
        v1 = a0 * r0[1] + a1 * r1[1]
        smin += min(v0, v1)
        smax += max(v0, v1)
    return (base0 + base1) / 2 - smin / 2, (base0 + base1) / 2 - smax / 2


def zt_baseline_n1(r0, r1, p0y, p1y):
    """n=1 时歧义类上的 minimax 无遗产基线（允许随机化的 D_t -> [0,1] 概率取 h1）。

    对每个目标观测 y，期望风险对 g(y) 线性 -> 最优点在端点；系数为
      c_y = 1/2 [ P_t0(y)(r0[1]-r0[0]) + P_t1(y)(r1[1]-r1[0]) ]
    g(y)=0 若 c_y>0，g(y)=1 若 c_y<0，c_y=0 时取 1/2。
    返回 (base0, base1, g)。
    """
    g = {}
    for y in (0, 1):
        c = F(1, 2) * (p0y[y] * (r0[1] - r0[0]) + p1y[y] * (r1[1] - r1[0]))
        if c > 0:
            g[y] = F(0)
        elif c < 0:
            g[y] = F(1)
        else:
            g[y] = F(1, 2)
    base0 = sum(p0y[y] * (r0[0] + g[y] * (r0[1] - r0[0])) for y in (0, 1))
    base1 = sum(p1y[y] * (r1[0] + g[y] * (r1[1] - r1[0])) for y in (0, 1))
    return base0, base1, g


def zt_e_prime(seq):
    """充分统计 E'：样本中是否出现 z2 / z3（二者互斥于各自源支持）。"""
    if "z2" in seq:
        return "z2"
    if "z3" in seq:
        return "z3"
    return "none"


def zt_bound_ok(m, eps, tau, g_max, L=ZT_L, tight_target=None):
    """Theorem 1 数值谓词：G_max <= 1/2*L*(m*eps ^ 1)，且 tau <= m*eps ^ 1。

    tight_target（如 tau/4）仅作世界对称性等式检查，不作为定理内容；缺省用 tau/4。
    """
    eps = F(eps)
    cur = min(F(m) * eps, F(1))
    bound = F(1, 2) * F(L) * cur
    tgt = tau / 4 if tight_target is None else tight_target
    return (F(g_max) <= bound) and (F(g_max) == F(tgt)) and (F(tau) <= cur)


def zt_baseline_minimax_mixed(r0, r1, denom=ZT_SYM_ORDER):
    """歧义类 {t0,t1} 上 n=0 的 minimax 无遗产基线（随机化常数，参数 p = P(h1)）。

    返回 (V_mm, p_star, base0, base1, grid_sups)：
      V_mm   = min_p 1/2 [ R_t0(p) + R_t1(p) ]（在 p 的 denom 点有理网格上取最小，含端点）
      p_star = 该网格上的最小点（并列取 sup 最小者）
      base_i = 情形 i 下的基线风险
      grid_sups = {(p): max(R_t0(p), R_t1(p))}
    """
    cands = []
    grid_sups = {}
    for i in range(denom + 1):
        p = F(i, denom)
        a = r0[0] + p * (r0[1] - r0[0])
        b = r1[0] + p * (r1[1] - r1[0])
        avg = (a + b) / 2
        sup_v = max(a, b)
        cands.append((avg, sup_v, p, a, b))
        grid_sups[p] = sup_v
    avg_min = min(c[0] for c in cands)
    tied = [c for c in cands if c[0] == avg_min]
    best = min(tied, key=lambda c: c[1])
    return best[0], best[2], best[3], best[4], grid_sups


def zero_transfer_section(chk):
    t0, t1 = zt_target_worlds()
    r0 = (zt_risk(t0, "h0"), zt_risk(t0, "h1"))
    r1 = (zt_risk(t1, "h0"), zt_risk(t1, "h1"))
    assert r0 == (F(1, 4), F(3, 4)), r0
    assert r1 == (F(3, 4), F(1, 4)), r1
    p0y = {0: F(3, 4), 1: F(1, 4)}
    p1y = {0: F(1, 4), 1: F(3, 4)}
    v_mm_sym, p_sym, base0_n0, base1_n0, sups_sym = zt_baseline_minimax_mixed(r0, r1)
    assert (base0_n0, base1_n0) == (F(1, 2), F(1, 2))
    base0_n1, base1_n1, g_n1 = zt_baseline_n1(r0, r1, p0y, p1y)

    out = {
        "model": {
            "Z": list(ZT_POINTS),
            "labels": ZT_LABEL,
            "H": list(ZT_HYP),
            "A": ["z2", "z3"],
            "target_risks": {
                "t0": {"h0": fjson(r0[0]), "h1": fjson(r0[1])},
                "t1": {"h0": fjson(r1[0]), "h1": fjson(r1[1])},
            },
            "V_mm_n0": fjson(v_mm_sym),
            "V_mm_n1": fjson((base0_n1 + base1_n1) / 2),
            "baseline_g_n1": {str(k): fjson(v) for k, v in g_n1.items()},
            "symmetry_note": "R_t0(h)+R_t1(h)=1 对一切 h（本世界对称性）；G_max=tau/4 与 eps=0 时 G=0 全部依赖此对称性，非 Theorem 1 内容。",
            "tau_note": "表中 tau = TV(L_0, L_1)（L_i 为 E=D_S 全样本律）= tau_E（E=全样本时）；一般 E=F(D_S) 有 tau_E <= tau。",
        },
        "n0_table": [],
        "e_forms": [],
        "n1_table": [],
        "asymmetric_target_class": {},
        "boundary_eps0": {},
        "pointwise": {},
        "corollary_1prime": {},
    }

    # ---- n=0：按 (m, eps) 穷举全部确定性承接器 rho: Z^m -> H ----
    for m in (1, 2, 3, 4):
        for eps in (F(0), F(1, 4), F(1, 2), F(3, 4)):
            ps0, ps1 = zt_source_worlds(eps)
            tau_single = dist_tv(ps0, ps1)
            l0 = dist_product(ps0, m)
            l1 = dist_product(ps1, m)
            tau = dist_tv(l0, l1)
            cur = min(m * eps, F(1))
            bound = F(1, 2) * ZT_L * cur
            cells = [(l0.get(t, F(0)), l1.get(t, F(0))) for t in zt_universe(m)]
            if m <= 3:
                tbl = receiver_gain_table(base0_n0, base1_n0, cells, r0, r1)
                gmax = max(tbl.keys())
                gmin = min(tbl.keys())
                nmax = tbl[gmax]
                nfun = sum(tbl.values())
                mode = "exhaustive_dp"
            else:
                gmax, gmin = receiver_gain_max_closed(base0_n0, base1_n0, cells, r0, r1)
                nmax = None
                nfun = 2 ** len(cells)
                mode = "closed_form"
            ok_pred = zt_bound_ok(m, eps, tau, gmax)
            ok = chk.check(
                "ZT n=0 m={} eps={}: G_max <= 1/2*L*(m*eps^1)，tau <= m*eps^1，且 G_max = tau/4（世界对称性等式）".format(m, fstr(eps)),
                ok_pred,
                "tau={} bound={} G_max={} nfun={}".format(fstr(tau), fstr(bound), fstr(gmax), nfun),
            )
            row = {
                "m": m, "eps": fjson(eps), "tau_single": fjson(tau_single), "tau": fjson(tau),
                "m_eps_cap": fjson(cur), "bound": fjson(bound), "g_max": fjson(gmax), "g_min": fjson(gmin),
                "n_functions": nfun, "n_attaining_max": nmax, "mode": mode, "passed": ok,
            }
            out["n0_table"].append(row)

    # ---- E 的形态（m=2, eps=1/4, n=0）：证明只依赖 E=F(D_S) ----
    eps = F(1, 4)
    ps0, ps1 = zt_source_worlds(eps)
    l0 = dist_product(ps0, 2)
    l1 = dist_product(ps1, 2)
    bound_e = F(1, 2) * ZT_L * min(2 * eps, F(1))
    forms = [
        ("constant", lambda s: 0),
        ("count_ones", lambda s: sum(ZT_LABEL[z] for z in s)),
        ("any_one_label", lambda s: 1 if any(ZT_LABEL[z] == 1 for z in s) else 0),
        ("all_one_label", lambda s: 1 if all(ZT_LABEL[z] == 1 for z in s) else 0),
        ("which_one_point", zt_e_prime),
        ("full_sample", lambda s: s),
    ]
    for name, fn in forms:
        q0 = pushforward(l0, fn)
        q1 = pushforward(l1, fn)
        tau_e = dist_tv(q0, q1)
        keys = sorted(set(q0) | set(q1), key=str)
        cells = [(q0.get(k, F(0)), q1.get(k, F(0))) for k in keys]
        tbl = receiver_gain_table(base0_n0, base1_n0, cells, r0, r1)
        gmax = max(tbl.keys())
        gmin = min(tbl.keys())
        nfun = sum(tbl.values())
        ok = chk.check(
            "ZT E 形态 {}: G_max = tau_E/4 <= 1/2*L*(m*eps) 且穷举计数=2^|E|".format(name),
            (gmax == tau_e / 4) and (gmax <= bound_e) and (nfun == 2 ** len(keys)),
            "tau_E={} G_max={} n_E_values={} n_functions={}".format(fstr(tau_e), fstr(gmax), len(keys), nfun),
        )
        out["e_forms"].append({
            "form": name, "tau_E": fjson(tau_e), "g_max": fjson(gmax), "g_min": fjson(gmin),
            "n_E_values": len(keys), "n_functions": nfun, "bound_m2": fjson(bound_e), "passed": ok,
        })

    # ---- n=1：E = E'（充分统计）与 E = D_S（全样本），穷举全部确定性承接器 ----
    for eps in (F(0), F(1, 4), F(1, 2), F(3, 4)):
        ps0, ps1 = zt_source_worlds(eps)
        l0 = dist_product(ps0, 2)
        l1 = dist_product(ps1, 2)
        cur = min(2 * eps, F(1))
        bound = F(1, 2) * ZT_L * cur
        # E'
        q0 = pushforward(l0, zt_e_prime)
        q1 = pushforward(l1, zt_e_prime)
        keys_e = sorted(set(q0) | set(q1))
        cells_e = []
        for k in keys_e:
            for y in (0, 1):
                cells_e.append((q0.get(k, F(0)) * p0y[y], q1.get(k, F(0)) * p1y[y]))
        tbl_e = receiver_gain_table(base0_n1, base1_n1, cells_e, r0, r1)
        gmax_e = max(tbl_e.keys())
        gmin_e = min(tbl_e.keys())
        nmax_e = tbl_e[gmax_e]
        nfun_e = sum(tbl_e.values())
        expect_nfun_e = 2 ** (len(keys_e) * 2)
        ok_e = chk.check(
            "ZT n=1 E=E' eps={}: 穷举 2^|E'|*2 个承接器 G_max <= 1/2*L*(m*eps^1)".format(fstr(eps)),
            (gmax_e <= bound) and (nfun_e == expect_nfun_e),
            "G_max={} bound={} nfun={} expect={}".format(fstr(gmax_e), fstr(bound), nfun_e, expect_nfun_e),
        )
        # E = D_S 全样本：cells = Z^2 x Y，穷举全部 2^32 个确定性承接器（按等价类 DP）
        cells_f = []
        for t in zt_universe(2):
            for y in (0, 1):
                cells_f.append((l0.get(t, F(0)) * p0y[y], l1.get(t, F(0)) * p1y[y]))
        tbl_f = receiver_gain_table(base0_n1, base1_n1, cells_f, r0, r1)
        gmax_f = max(tbl_f.keys())
        gmin_f = min(tbl_f.keys())
        nmax_f = tbl_f[gmax_f]
        nfun_f = sum(tbl_f.values())
        gmax_f_closed, gmin_f_closed = receiver_gain_max_closed(base0_n1, base1_n1, cells_f, r0, r1)
        ok_f = chk.check(
            "ZT n=1 E=D_S eps={}: 穷举 2^32 个承接器 G_max <= 1/2*L*(m*eps^1) 且与闭式一致".format(fstr(eps)),
            (gmax_f <= bound) and (nfun_f == 2 ** len(cells_f)) and (gmax_f == gmax_f_closed),
            "G_max={} closed={} bound={} nfun={}".format(fstr(gmax_f), fstr(gmax_f_closed), fstr(bound), nfun_f),
        )
        out["n1_table"].append({
            "eps": fjson(eps), "m": 2, "bound": fjson(bound),
            "E_prime": {"tau_E": fjson(dist_tv(q0, q1)), "g_max": fjson(gmax_e), "g_min": fjson(gmin_e),
                        "n_functions": nfun_e, "n_attaining_max": nmax_e,
                        "V_mm": fjson((base0_n1 + base1_n1) / 2), "passed": ok_e},
            "E_full_sample": {"g_max": fjson(gmax_f), "g_min": fjson(gmin_f), "n_functions": nfun_f,
                              "n_attaining_max": nmax_f, "passed": ok_f},
        })

    # ---- 非对称目标类的稳健性：只检 Theorem 1 的上界（不用 G_max = tau/4） ----
    ta0, ta1 = zt_target_worlds_asym()
    ra = (zt_risk(ta0, "h0"), zt_risk(ta0, "h1"))
    rb = (zt_risk(ta1, "h0"), zt_risk(ta1, "h1"))
    v_asym, p_asym, ba0, ba1, sups_asym = zt_baseline_minimax_mixed(ra, rb)
    asym_rows = []
    asym_ok_all = True
    for eps in (F(0), F(1, 4), F(1, 2)):
        ps0, ps1 = zt_source_worlds(eps)
        la0 = dist_product(ps0, 2)
        la1 = dist_product(ps1, 2)
        tau_a = dist_tv(la0, la1)
        cur = min(2 * eps, F(1))
        bound_a = F(1, 2) * ZT_L * cur
        cells_a = [(la0.get(t, F(0)), la1.get(t, F(0))) for t in zt_universe(2)]
        gmax_a, gmin_a = receiver_gain_max_closed(ba0, ba1, cells_a, ra, rb)
        ok_a = (gmax_a <= bound_a) and ((eps != 0) or (gmax_a == 0))
        asym_ok_all = asym_ok_all and ok_a
        asym_rows.append({"eps": fjson(eps), "tau": fjson(tau_a), "bound": fjson(bound_a),
                          "g_max": fjson(gmax_a), "g_min": fjson(gmin_a), "passed": ok_a})
    sym_eq_check = (ra[0] + rb[0] != 1) and (ra[1] + rb[1] != 1)
    ok_asym = chk.check(
        "ZT 非对称目标类稳健性：R_t0+R_t1 != 1；G_max <= 1/2*L*(m*eps^1)（eps=0,1/4,1/2）且 eps=0 时 G_max = 0（只检 <= 界，不检 G=tau/4）",
        asym_ok_all and sym_eq_check and (v_asym == F(17, 40)),
        "V_mm={} p*={} R_t0={} R_t1={} rows={}".format(
            fstr(v_asym), fstr(p_asym), str(ra), str(rb),
            [(r["eps"]["exact"], r["g_max"]["exact"]) for r in asym_rows]))
    out["asymmetric_target_class"] = {
        "t0_risks": {"h0": fjson(ra[0]), "h1": fjson(ra[1])},
        "t1_risks": {"h0": fjson(rb[0]), "h1": fjson(rb[1])},
        "V_mm": fjson(v_asym), "p_star": fjson(p_asym),
        "rows": asym_rows, "passed": ok_asym,
    }

    # ---- 边界 eps=0：sup_rho G = 0（G<=0 归约），不强断言全部相等；点态 Delta 互补 ----
    eps0 = F(0)
    ps0, ps1 = zt_source_worlds(eps0)
    l0 = dist_product(ps0, 2)
    l1 = dist_product(ps1, 2)
    cells = [(l0.get(t, F(0)), l1.get(t, F(0))) for t in zt_universe(2)]
    tbl = receiver_gain_table(base0_n0, base1_n0, cells, r0, r1)
    gmax_eps0 = max(tbl.keys())
    gmin_eps0 = min(tbl.keys())
    ok_eps0 = chk.check(
        "ZT eps=0 n=0：sup_rho G(rho) = 0（即对全部 2^16 个承接器 G <= 0；本对称世界因 R_t0+R_t1=1 进一步全部等 0）",
        (gmax_eps0 == 0) and (sum(tbl.values()) == 65536),
        "max={} min={} distinct=({}) count={}".format(
            fstr(gmax_eps0), fstr(gmin_eps0), [fstr(k) for k in tbl], sum(tbl.values())),
    )

    # eps=0, n=1：E=D_S 下 sup_rho G = 0（承接器最多与 minimax 基线打平）
    cells_f0 = []
    for t in zt_universe(2):
        for y in (0, 1):
            cells_f0.append((l0.get(t, F(0)) * p0y[y], l1.get(t, F(0)) * p1y[y]))
    tbl_f0 = receiver_gain_table(base0_n1, base1_n1, cells_f0, r0, r1)
    gmax_f0 = max(tbl_f0.keys())
    chk.check("ZT eps=0 n=1 E=D_S: sup_rho G(rho)=0（G<=0 对全部 2^32 个承接器）", gmax_f0 == 0,
              "G_max={} count_at_max={}".format(fstr(gmax_f0), tbl_f0[gmax_f0]))

    # 点态 Delta：eps=1/4, n=0 的最优承接器
    epsq = F(1, 4)
    ps0q, ps1q = zt_source_worlds(epsq)
    l0q = dist_product(ps0q, 2)
    l1q = dist_product(ps1q, 2)
    rec = {}
    for t in zt_universe(2):
        rec[t] = "h1" if l1q.get(t, F(0)) > l0q.get(t, F(0)) else "h0"
    r0_rho = sum(l0q.get(t, F(0)) * zt_risk(t0, rec[t]) for t in zt_universe(2))
    r1_rho = sum(l1q.get(t, F(0)) * zt_risk(t1, rec[t]) for t in zt_universe(2))
    d0 = base0_n0 - r0_rho
    d1 = base1_n0 - r1_rho
    g_star = (base0_n0 + base1_n0) / 2 - (r0_rho + r1_rho) / 2
    chk.check("ZT 点态 Delta 互补：最优承接器 Delta_0>0, Delta_1<0, Delta_0+Delta_1=2G=tau/2",
              (d0 > 0) and (d1 < 0) and (d0 + d1 == 2 * g_star) and (g_star == dist_tv(l0q, l1q) / 4),
              "Delta_0={} Delta_1={} G={} tau={}".format(fstr(d0), fstr(d1), fstr(g_star), fstr(dist_tv(l0q, l1q))))
    out["pointwise"] = {
        "eps": fjson(epsq),
        "best_receiver_pattern": {str(t): rec[t] for t in zt_universe(2)},
        "risk_scenario0": fjson(r0_rho), "risk_scenario1": fjson(r1_rho),
        "Delta_0": fjson(d0), "Delta_1": fjson(d1), "G": fjson(g_star),
        "tau": fjson(dist_tv(l0q, l1q)),
    }

    # 点态：eps=0 时固定取 h1 的承接器 -> Delta_0=-1/4, Delta_1=+1/4
    r0_h1 = (base0_n0 - zt_risk(t0, "h1"))
    r1_h1 = (base1_n0 - zt_risk(t1, "h1"))
    r0_h0 = (base0_n0 - zt_risk(t0, "h0"))
    r1_h0 = (base1_n0 - zt_risk(t1, "h0"))
    chk.check("ZT eps=0 点态：rho=h1 时 (Delta_0,Delta_1)=(-1/4,+1/4)，rho=h0 时 (+1/4,-1/4)（互补，和=0）",
              (r0_h1 == F(-1, 4)) and (r1_h1 == F(1, 4)) and (r0_h0 == F(1, 4)) and (r1_h0 == F(-1, 4)),
              "h1: ({},{})  h0: ({},{})".format(fstr(r0_h1), fstr(r1_h1), fstr(r0_h0), fstr(r1_h0)))
    out["boundary_eps0"] = {
        "n0_sup_gain": fjson(gmax_eps0),
        "n0_min_gain": fjson(gmin_eps0),
        "n0_distinct_values": [fstr(k) for k in tbl],
        "n1_full_sample_sup_gain": fjson(gmax_f0),
        "n1_count_attaining_max": tbl_f0[gmax_f0],
        "pointwise_eps0": {
            "rho_h1_Delta0": fjson(r0_h1), "rho_h1_Delta1": fjson(r1_h1),
            "rho_h0_Delta0": fjson(r0_h0), "rho_h0_Delta1": fjson(r1_h0),
        },
    }

    # ---- Corollary 1'：固定源（eps=0）下 inf_rho sup_P = inf_{h0 in R0} sup_P ----
    # 承接器族（eps=0 时 E 为点质量 (z0,z0)；随机化承接器 = 以概率 p 取 h1）与
    # 基线族（n=0 的随机化常数，参数 p）各取 p 的 17 点有理网格，精确算 inf_p sup_i。
    grid = [F(i, ZT_SYM_ORDER) for i in range(ZT_SYM_ORDER + 1)]
    lhs_sups = []
    rhs_sups = []
    for p in grid:
        # 承接器路径：E 固定为 (z0,z0)；rho 以概率 p 输出 h1
        lhs0 = (1 - p) * zt_risk(t0, "h0") + p * zt_risk(t0, "h1")
        lhs1 = (1 - p) * zt_risk(t1, "h0") + p * zt_risk(t1, "h1")
        lhs_sups.append(max(lhs0, lhs1))
        # 基线路径：h0(D_t) 以概率 p 输出 h1（n=0 时 D_t 为单点，随机化常数）
        rhs0 = (1 - p) * r0[0] + p * r0[1]
        rhs1 = (1 - p) * r1[0] + p * r1[1]
        rhs_sups.append(max(rhs0, rhs1))
    lhs_inf = min(lhs_sups)
    rhs_inf = min(rhs_sups)
    det_sup = max(lhs_sups[0], lhs_sups[-1])
    equal_families = (lhs_sups == rhs_sups) and (lhs_inf == rhs_inf)
    ok_cor = chk.check(
        "Cor 1' eps=0：承接器族与基线族在 17 点随机化网格上 sup 逐点相等（inf sup = 1/2，p=1/2 达到）；确定性 p in {0,1} 的 sup = 3/4",
        equal_families and (lhs_inf == F(1, 2)) and (det_sup == F(3, 4)) and all(s >= F(1, 2) for s in lhs_sups),
        "lhs_inf={} rhs_inf={} det_sup={} grid={}".format(fstr(lhs_inf), fstr(rhs_inf), fstr(det_sup), len(grid)))
    out["corollary_1prime"] = {
        "minimax_inf_sup_mixed": fjson(lhs_inf),
        "baseline_minimax_inf_sup_mixed": fjson(rhs_inf),
        "deterministic_sup": fjson(det_sup),
        "families_equal_on_grid": bool(equal_families),
        "grid_points": len(grid),
        "note": "17 点有理网格穷举 + 分段线性最小值在 p=1/2（交点）；确定性 p in {0,1} 的 sup = 3/4。",
    }

    return out


# ===========================================================================
# 2. 正迁移（T1/T2 成立）：02 引理 1 / 定理 1 实例 + 自洽精确并界 + 证书边际
# ===========================================================================
#
# X = {1,2,3,4}；机制 p(x)=P(Y=1|x) = (0, 3/4, 1/4, 1)（源/目标共享 => T1 精确成立）。
# H = 阈值类 h_k(x) = 1[x >= k]，k in {1..5}（h_1 恒 1，h_5 恒 0）；0-1 损失 L=1。
# 源世界 P_S = (1/10, 4/10, 2/10, 3/10)；目标世界族
#   P_t(lam) = (1/10, (4-lam)/10, (2+lam)/10, 3/10)，lam in [0, 4]（P_t(0)=P_S）。
# 源经验 D_S：m=20 的分层计数表（见 PT_DS_COUNTS），经验风险恰等于总体风险。
# 继承先验 Q(h) prop 2^{-k_S(h)}（k_S(h)=h 在 D_S 上的错误数）；训练器为 Gibbs 后验
#   P(h|D_t) prop prior(h) * 2^{-k_t(h;D_t)}；基线 = 均匀先验（无遗产）同预算 n。
# 搬运界（T2 的 density-ratio 形式，02 引理 1(c) / 定理 1(2)）：C = max_x P_t/P_S
#   => 对任意 h: R_t(h) <= C R_S(h)。
# TV 界（02 引理 1(a) / 定理 1(1)）：|R_t(h) - R_S(h)| <= L*TV(P_S,P_t)。
# 02 命题 3(b) 证书边际：M_B := b0 - r_S/eps_B，b0=41/100（n=0 均匀先验 Gibbs 风险，无遗产基线），
#   r_S = R_S(Gibbs Q) = 2333/8020，eps_B := 1/C(lam) = 2/(2+lam)；
#   M_B > 0 <=> eps_B > eps_B* := r_S/b0 = 11665/16441；证书阈值 lam_cert = 9552/11665。
# 02 猜想 1（真实 Delta 符号翻转）：n=0 时 Delta_0(lam) = (4776-1275*lam)/40100，lambda* = 1592/425。
#
# 注意：本模块的"PAC-Bayes 式界"是自洽精确并集界（精确二项枚举，无 exp/log），
#   不是 02 引理 2 / 定理 2 的 ln/sqrt 型界，也不含 KL 节省 S(Q)。
# ===========================================================================

PT_X = (1, 2, 3, 4)
PT_PY1 = {1: F(0), 2: F(3, 4), 3: F(1, 4), 4: F(1)}
PT_HYP = ("h1", "h2", "h3", "h4", "h5")
PT_K = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5}
PT_DS_COUNTS = {
    (1, 0): 2, (1, 1): 0,
    (2, 0): 2, (2, 1): 6,
    (3, 0): 3, (3, 1): 1,
    (4, 0): 0, (4, 1): 6,
}
PT_M_SRC = 20
PT_LAM_HOST = F(1, 2)
PT_B0 = F(41, 100)               # b0：n=0 均匀先验 Gibbs 风险（= 平均 R_t，无遗产基线）
PT_PB_NS = (1, 2, 3, 4, 8, 16)   # 精确并界的样本量列表


def pt_pred(h, x):
    return 1 if x >= PT_K[h] else 0


def pt_loss(h, x, y):
    return 0 if pt_pred(h, x) == y else 1


def pt_risk(dist_x, h):
    tot = F(0)
    for x in PT_X:
        px = PT_PY1[x]
        tot += dist_x[x] * (px if pt_pred(h, x) == 0 else 1 - px)
    return tot


def pt_risk_map(dist_x):
    return {h: pt_risk(dist_x, h) for h in PT_HYP}


def pt_source_dist():
    return {1: F(1, 10), 2: F(2, 5), 3: F(1, 5), 4: F(3, 10)}


def pt_target_dist(lam):
    lam = F(lam)
    return {1: F(1, 10), 2: (4 - lam) / 10, 3: (2 + lam) / 10, 4: F(3, 10)}


def pt_sample_points(dist_x):
    pts = []
    for x in PT_X:
        px = PT_PY1[x]
        p0 = dist_x[x] * (1 - px)
        p1 = dist_x[x] * px
        if p0:
            pts.append(((x, 0), p0))
        if p1:
            pts.append(((x, 1), p1))
    return pts


def pt_errors_counts(h, counts):
    return sum(c for (x, y), c in counts.items() if pt_pred(h, x) != y)


def pt_source_prior():
    kS = {h: pt_errors_counts(h, PT_DS_COUNTS) for h in PT_HYP}
    w = {h: F(1, 2 ** kS[h]) for h in PT_HYP}
    Z = sum(w.values())
    return {h: w[h] / Z for h in PT_HYP}, kS


def pt_uniform_prior():
    return {h: F(1, len(PT_HYP)) for h in PT_HYP}


def pt_posterior(prior, seq):
    errs = {h: sum(1 for (x, y) in seq if pt_loss(h, x, y)) for h in PT_HYP}
    w = {h: prior[h] * F(1, 2 ** errs[h]) for h in PT_HYP}
    Z = sum(w.values())
    return {h: w[h] / Z for h in PT_HYP}, errs, w, Z


def pt_gibbs_risk(post, rmap):
    return sum(post[h] * rmap[h] for h in PT_HYP)


def pt_sequences(pts, n):
    """显式序列枚举（n 小；n=4 为 1296 条）。"""
    seqs = [((), F(1))]
    for _ in range(n):
        seqs = [(s + (pt,), pr * p) for s, pr in seqs for pt, p in pts]
    return seqs


def pt_count_states(pts, n):
    """把 n 个 i.i.d. 样本按支撑点计数向量聚合：[((c_0..c_{k-1}), 多项概率)]，精确 Fraction。"""
    k = len(pts)
    probs = [p for _, p in pts]
    nf = factorial(n)
    out = []

    def rec(i, rem, counts, denom_prod, prob_prod):
        if i == k - 1:
            pr = prob_prod * (probs[i] ** rem) * F(nf, denom_prod * factorial(rem))
            out.append((counts + (rem,), pr))
            return
        pw = F(1)
        for c in range(rem + 1):
            rec(i + 1, rem - c, counts + (c,), denom_prod * factorial(c), prob_prod * pw)
            pw *= probs[i]

    rec(0, n, (), 1, F(1))
    return out


def pt_expected_gibbs(dist_x, prior, n):
    rmap = pt_risk_map(dist_x)
    pts = pt_sample_points(dist_x)
    tot = F(0)
    for s, pr in pt_sequences(pts, n):
        post, _, _, _ = pt_posterior(prior, s)
        tot += pr * pt_gibbs_risk(post, rmap)
    return tot


def pt_delta_gibbs(n, lam):
    dist = pt_target_dist(lam)
    rmap = pt_risk_map(dist)
    q_prior, _ = pt_source_prior()
    e_unif = pt_expected_gibbs(dist, pt_uniform_prior(), n)
    e_q = pt_expected_gibbs(dist, q_prior, n)
    return e_unif - e_q, e_unif, e_q, rmap


def pt_density_ratio(dist_t):
    src = pt_source_dist()
    return max(dist_t[x] / src[x] for x in PT_X)


def pt_full_class_risk_pairs(dist_t):
    """全部 16 个 labeling f: X->{0,1} 的 (R_S(f), R_t(f))。"""
    src = pt_source_dist()
    out = []
    for mask in range(16):
        f = {x: (mask >> (x - 1)) & 1 for x in PT_X}
        rs = F(0)
        rt = F(0)
        for x in PT_X:
            px = PT_PY1[x]
            loss41 = px if f[x] == 0 else 1 - px
            rs += src[x] * loss41
            rt += dist_t[x] * loss41
        out.append((mask, f, rs, rt))
    return out


def pt_erm_rule_expected(dist_x, n, tie_prior=None):
    """确定性 ERM 承接器（在 H 上取经验错误最小者）的精确期望风险。"""
    rmap = pt_risk_map(dist_x)
    pts = pt_sample_points(dist_x)
    tot = F(0)
    for s, pr in pt_sequences(pts, n):
        errs = {h: sum(1 for (x, y) in s if pt_loss(h, x, y)) for h in PT_HYP}
        best = min(errs.values())
        cands = [h for h in PT_HYP if errs[h] == best]
        if tie_prior is None:
            pick = cands[0]
        else:
            mx = max(tie_prior[h] for h in cands)
            pick = next(h for h in cands if tie_prior[h] == mx)
        tot += pr * rmap[pick]
    return tot


def pt_binom_pmf(q, n):
    q = F(q)
    return {j: comb(n, j) * q ** j * (1 - q) ** (n - j) for j in range(n + 1)}


def pt_binom_window_prob(q, n, d):
    """P(|Rhat - q| <= d)，Rhat ~ Bin(n, q)/n；d 为 Fraction（自动按网格比较 |j - q n| <= d n）。"""
    q = F(q)
    d = F(d)
    pmf = pt_binom_pmf(q, n)
    return sum(pr for j, pr in pmf.items() if abs(F(j, n) - q) <= d)


def pt_eta_for_h(q, n, delta_each):
    """最小 d/n（d=0..n）使 P(|Rhat - q| <= d/n) >= 1 - delta_each。返回 (d_frac, p_at, p_prev)。"""
    for d in range(0, n + 1):
        p_at = pt_binom_window_prob(q, n, F(d, n))
        if p_at >= 1 - F(delta_each):
            p_prev = pt_binom_window_prob(q, n, F(d - 1, n)) if d >= 1 else F(0)
            return F(d, n), p_at, p_prev
    return None, F(1), F(1)


def pt_eta_is_valid(q, n, delta_each, d):
    """eta 的"可行且最小"谓词：P(|Rhat-q| <= d) >= 1-delta 且 (d=0 或 P(... <= d-1/n) < 1-delta)。"""
    q = F(q)
    d = F(d)
    if d < 0 or d > 1:
        return False
    k = d * n
    if k.denominator != 1:
        return False
    if pt_binom_window_prob(q, n, d) < 1 - F(delta_each):
        return False
    if d > 0 and pt_binom_window_prob(q, n, d - F(1, n)) >= 1 - F(delta_each):
        return False
    return True


def pt_pb_details(dist_x, n, delta_each, priors):
    """自洽精确并界（计数向量聚合；不是 02 引理 2/定理 2 的 ln/sqrt 型 PAC-Bayes 界）。

    eta_h = 最小 d/n 使 P(|Rhat_h - R_t(h)| <= d/n) >= 1 - delta_each（Rhat_h ~ Bin(n, R_t(h))/n）；
    eta_max = max_h eta_h；好事件 E = {D_t: 对所有 h, |Rhat_h - R_t(h)| <= eta_max}；
    P(E) >= 1 - sum_h delta_each = 1 - 1/10（并集界，与 h 间相关性无关；P(E) 由计数向量精确给出）。
    在 E 上对任意后验 P：R_Gibbs(P) <= Rhat_Gibbs(P; D_t) + eta_max。
    另有逐样本紧界：R_Gibbs(P) <= Rhat_Gibbs(P; D_t) + J(D_t)，J := max_h |Rhat_h - R_t(h)|；
    其紧性用对抗后验（点质量于 argmax_h (R_t - Rhat)）检验：max_h (R_t - Rhat) <= J，且可达等号。
    """
    rmap = pt_risk_map(dist_x)
    pts = pt_sample_points(dist_x)
    loss_vec = {h: tuple(pt_loss(h, x, y) for (x, y), _ in pts) for h in PT_HYP}
    eta = {}
    eta_minimal = {}
    eta_p_at = {}
    for h in PT_HYP:
        d, p_at, p_prev = pt_eta_for_h(rmap[h], n, delta_each)
        eta[h] = d
        eta_p_at[h] = p_at
        eta_minimal[h] = pt_eta_is_valid(rmap[h], n, delta_each, d)
    eta_max = max(eta.values())
    stats = {}
    for name in priors:
        stats[name] = {
            "actual_mean": F(0), "rhat_mean": F(0), "max_excess_on_good": None,
            "max_excess_tight_all": None, "n_good": 0,
        }
    prob_good = F(0)
    n_good = 0
    n_states = 0
    adv_excess_max = None
    adv_tight_attained = False
    for counts, pr in pt_count_states(pts, n):
        n_states += 1
        errs = {h: sum(counts[i] * loss_vec[h][i] for i in range(len(pts))) for h in PT_HYP}
        rhat = {h: F(errs[h], n) for h in PT_HYP}
        j_dev = max(abs(rhat[h] - rmap[h]) for h in PT_HYP)
        good = j_dev <= eta_max
        if good:
            prob_good += pr
            n_good += 1
        # 对抗后验 delta_h：actual = R_t(h)，bound = Rhat(h) + J
        gap_adv = max(rmap[h] - rhat[h] for h in PT_HYP)
        ex_adv = gap_adv - j_dev
        if adv_excess_max is None or ex_adv > adv_excess_max:
            adv_excess_max = ex_adv
        if ex_adv == 0:
            adv_tight_attained = True
        for name, prior in priors.items():
            post = {h: prior[h] * F(1, 2 ** errs[h]) for h in PT_HYP}
            Z = sum(post.values())
            post = {h: post[h] / Z for h in PT_HYP}
            actual = pt_gibbs_risk(post, rmap)
            rhat_g = pt_gibbs_risk(post, rhat)
            st = stats[name]
            st["actual_mean"] += pr * actual
            st["rhat_mean"] += pr * rhat_g
            ex = actual - (rhat_g + (eta_max if good else j_dev))
            if good:
                st["n_good"] += 1
                if st["max_excess_on_good"] is None or ex > st["max_excess_on_good"]:
                    st["max_excess_on_good"] = ex
            ex_t = actual - (rhat_g + j_dev)
            if st["max_excess_tight_all"] is None or ex_t > st["max_excess_tight_all"]:
                st["max_excess_tight_all"] = ex_t
    rmax = max(rmap.values())
    return {
        "n": n, "delta_each": delta_each, "eta": eta, "eta_p_at": eta_p_at,
        "eta_minimal": eta_minimal, "eta_max": eta_max,
        "eta_max_lt_half": eta_max < F(1, 2),
        "eta_max_lt_max_risk": eta_max < rmax,
        "max_risk": rmax,
        "prob_good": prob_good, "n_good_states": n_good, "n_states": n_states,
        "prob_good_lt_1": prob_good < 1,
        "adv_excess_max": adv_excess_max, "adv_tight_attained": adv_tight_attained,
        "stats": stats,
    }


def pt_certificate_margin(lam, b0=PT_B0, r_s=None):
    """02 命题 3(b) 的证书边际（显式映射）：eps_B := 1/C(lam) = 2/(2+lam)，
    r_S := R_S(Gibbs Q) = 2333/8020，M_B := b0 - r_S/eps_B，eps_B* := r_S/b0。
    """
    lam = F(lam)
    if r_s is None:
        q_prior, _ = pt_source_prior()
        rmap_s = pt_risk_map(pt_source_dist())
        r_s = sum(q_prior[h] * rmap_s[h] for h in PT_HYP)
    eps_b = F(2) / (2 + lam)
    eps_star = r_s / b0
    m_b = b0 - r_s / eps_b
    return {"lam": lam, "b0": b0, "r_s": r_s, "eps_B": eps_b, "eps_star": eps_star, "M_B": m_b}


def pt_certificate_ok(b0, r_s, eps_b):
    """谓词：证书边际的等价式 M_B > 0 <=> eps_B > r_S/b0（两边同乘 b0*eps_B > 0）。

    合法域：b0 > 0、r_S >= 0、0 < eps_B <= 1（lam >= 0 时 eps_B = 1/C(lam) = 2/(2+lam) 落在此域）。
    域外（eps_B <= 0、eps_B > 1、b0 <= 0、r_S < 0）一律返回 False：使谓词可被坏输入证伪
    （域内该等价式是代数恒等式；tests 用域外输入断言 False，杀"恒真"变异）。
    """
    b0 = F(b0)
    r_s = F(r_s)
    eps_b = F(eps_b)
    if b0 <= 0 or r_s < 0 or eps_b <= 0 or eps_b > 1:
        return False
    return ((b0 - r_s / eps_b) > 0) == (eps_b * b0 > r_s)


def pt_transport_prior_check(dist_x, C, prior_q, n):
    """自洽 transport-prior 界（本文式，由 02 引理 1(c) 两次导出；02 无逐字同式）：

        R_t(Gibbs P) <= C * (max_h w_h / Z) * R_S(Gibbs Q),
        w_h = 2^{-k_t(h;D_t)}, Z = sum_h Q(h) w_h。
    同时检查 R_t(Gibbs P) <= C * R_S(Gibbs P)。
    返回逐 D_t 的最大超出量（<=0 表示界 >= 实际）。
    """
    rmap = pt_risk_map(dist_x)
    rmap_s = pt_risk_map(pt_source_dist())
    r_s_q = sum(prior_q[h] * rmap_s[h] for h in PT_HYP)
    pts = pt_sample_points(dist_x)
    max_excess = None
    max_excess_2 = None
    min_ratio_bound = None
    max_ratio_bound = None
    for s, pr in pt_sequences(pts, n):
        post, errs, _, _ = pt_posterior(prior_q, s)
        like = {h: F(1, 2 ** errs[h]) for h in PT_HYP}
        Z = sum(prior_q[h] * like[h] for h in PT_HYP)
        wmax = max(like.values())
        bound = C * (wmax / Z) * r_s_q
        actual = pt_gibbs_risk(post, rmap)
        ex = actual - bound
        if max_excess is None or ex > max_excess:
            max_excess = ex
        if min_ratio_bound is None or bound < min_ratio_bound:
            min_ratio_bound = bound
        if max_ratio_bound is None or bound > max_ratio_bound:
            max_ratio_bound = bound
        rs_g = sum(post[h] * rmap_s[h] for h in PT_HYP)
        ex2 = actual - C * rs_g
        if max_excess_2 is None or ex2 > max_excess_2:
            max_excess_2 = ex2
    return {
        "C": C, "R_S_Gibbs_Q": r_s_q, "max_excess": max_excess,
        "max_excess_transport_only": max_excess_2,
        "bound_min": min_ratio_bound, "bound_max": max_ratio_bound,
    }


def positive_transfer_section(chk):
    src = pt_source_dist()
    q_prior, k_s = pt_source_prior()
    rmap_s = pt_risk_map(src)
    lam_host = PT_LAM_HOST
    t_host = pt_target_dist(lam_host)
    rmap_t = pt_risk_map(t_host)

    out = {
        "model": {
            "X": list(PT_X),
            "mechanism_P_Y1_given_X": {str(k): fjson(v) for k, v in PT_PY1.items()},
            "H": list(PT_HYP),
            "P_S": {str(k): fjson(v) for k, v in src.items()},
            "P_t_host": {"lam": fjson(lam_host), "dist": {str(k): fjson(v) for k, v in t_host.items()}},
            "D_S_counts": {"{},{}".format(x, y): c for (x, y), c in PT_DS_COUNTS.items()},
            "m_S": PT_M_SRC,
            "source_error_counts_kS": {h: k_s[h] for h in PT_HYP},
            "source_prior_Q": {h: fjson(q_prior[h]) for h in PT_HYP},
            "R_S": {h: fjson(rmap_s[h]) for h in PT_HYP},
            "R_t_host": {h: fjson(rmap_t[h]) for h in PT_HYP},
            "PB_note": "精确二项并界是自洽玩具（自洽精确并集界），不是 02 引理 2/定理 2 的 ln/sqrt 型 PAC-Bayes 界，也不含 KL 节省 S(Q)。",
        },
        "source_prior_consistency": {},
        "transport": {},
        "tv_bound": {},
        "delta_table": [],
        "erm_rule_table": [],
        "pac_bayes": [],
        "transport_prior_bound": [],
        "threshold_family": {},
        "certificate_margin_02prop3b": {},
    }

    # 源数据 D_S 的分层样本经验风险 == 总体风险
    emp = {h: F(pt_errors_counts(h, PT_DS_COUNTS), PT_M_SRC) for h in PT_HYP}
    ok = all(emp[h] == rmap_s[h] for h in PT_HYP)
    chk.check("PT 源数据 D_S 分层：经验风险 == 总体风险 R_S（5/5 假设）", ok,
              ", ".join("{}:{}={}".format(h, fstr(emp[h]), fstr(rmap_s[h])) for h in PT_HYP))
    out["source_prior_consistency"] = {
        "kS": {h: k_s[h] for h in PT_HYP},
        "empirical_equals_population": ok,
        "empirical": {h: fjson(emp[h]) for h in PT_HYP},
    }

    # ---- 搬运界（density ratio）与 TV/overlap 界 ----
    C = pt_density_ratio(t_host)
    ratios_h = {h: (rmap_t[h] / rmap_s[h]) for h in PT_HYP}
    max_ratio_h = max(ratios_h.values())
    pairs = pt_full_class_risk_pairs(t_host)
    ratios_full = [rt / rs for (_, _, rs, rt) in pairs if rs > 0]
    max_ratio_full = max(ratios_full)
    ok_t = all(rmap_t[h] <= C * rmap_s[h] for h in PT_HYP)
    ok_full = all(rt <= C * rs for (_, _, rs, rt) in pairs)
    point_ratio = max(pt_target_dist(lam_host)[x] / src[x] for x in PT_X)
    chk.check("PT 搬运界（02 引理 1(c)/定理 1(2) 实例）：对全部 h in H 及全部 16 个 labeling, R_t <= C*R_S；max ratio(风险)=11/10 <= C=5/4=逐点似然比上确界",
              ok_t and ok_full and (max_ratio_h == F(11, 10)) and (C == F(5, 4)) and (point_ratio == C)
              and (max_ratio_full == F(11, 10)),
              "C={} point_ratio={} max_ratio_H={} max_ratio_full16={}".format(
                  fstr(C), fstr(point_ratio), fstr(max_ratio_h), fstr(max_ratio_full)))
    out["transport"] = {
        "C_density_ratio": fjson(C),
        "pointwise_likelihood_ratio_sup": fjson(point_ratio),
        "ratios_over_H": {h: fjson(ratios_h[h]) for h in PT_HYP},
        "max_ratio_over_H": fjson(max_ratio_h),
        "max_ratio_over_full_16": fjson(max_ratio_full),
        "bound_holds_all_H": ok_t,
        "bound_holds_full_16": ok_full,
        "tightness_note": "风险比在 H 与 16 个 labeling 上都只达 11/10 < C=5/4：标签随机，任一假设在每个 x 上至少付 min(p,1-p) 的不可约损失；C 是逐点似然比上确界（在 x=3 处达到）。",
    }

    tv_val = dist_tv(src, t_host)
    ov = 1 - tv_val
    diffs_h = {h: abs(rmap_t[h] - rmap_s[h]) for h in PT_HYP}
    max_diff_h = max(diffs_h.values())
    max_diff_full = max(abs(rt - rs) for (_, _, rs, rt) in pairs)
    ok_tv = all(diffs_h[h] <= tv_val for h in PT_HYP)
    ok_tv_full = all(abs(rt - rs) <= tv_val for (_, _, rs, rt) in pairs)
    chk.check("PT TV/overlap 界（02 引理 1(a)/定理 1(1) 实例）：|R_t(h)-R_S(h)| <= L*TV=1/20 对 H 与全部 16 个 labeling 成立；实际 max=1/40；ov=19/20",
              ok_tv and ok_tv_full and (max_diff_h == F(1, 40)) and (max_diff_full == F(1, 40)) and (tv_val == F(1, 20)),
              "TV={} ov={} max_diff_H={} max_diff_full16={}".format(fstr(tv_val), fstr(ov), fstr(max_diff_h), fstr(max_diff_full)))
    out["tv_bound"] = {
        "TV": fjson(tv_val), "overlap": fjson(ov),
        "max_abs_diff_over_H": fjson(max_diff_h), "max_abs_diff_over_full_16": fjson(max_diff_full),
        "tightness_note": "TV 上界 L*TV=1/20 未被达到（actual max=1/40）：在 2 个 x 点非零的差异要求假设在两点同时取 0 损失，而随机标签下每点最小损失为 1/4。",
    }

    # ---- Delta_n(lam) 表（主机 lam=1/2） ----
    for n in (0, 1, 2, 3, 4):
        d, eu, eq, _ = pt_delta_gibbs(n, lam_host)
        ok = chk.check("PT 主机 lam=1/2, n={}: Delta_n = E_unif - E_Q > 0".format(n), d > 0,
                       "E_unif={} E_Q={} Delta={}".format(fstr(eu), fstr(eq), fstr(d)))
        out["delta_table"].append({
            "n": n, "lam": fjson(lam_host), "E_uniform": fjson(eu), "E_Q": fjson(eq),
            "Delta": fjson(d), "passed": ok,
        })

    # ---- 确定性 ERM 规则（先验破平局） ----
    for n in (1, 2):
        e0 = pt_erm_rule_expected(t_host, n, None)
        e1 = pt_erm_rule_expected(t_host, n, q_prior)
        d = e0 - e1
        ok = chk.check("PT 规则搬运 n={}: 继承先验破平局的 ERM 优于无遗产 ERM（Delta>0）".format(n), d > 0,
                       "E_base={} E_prior={} Delta={}".format(fstr(e0), fstr(e1), fstr(d)))
        out["erm_rule_table"].append({
            "n": n, "E_base": fjson(e0), "E_prior": fjson(e1), "Delta": fjson(d), "passed": ok,
        })

    # ---- 自洽精确二项并界（不是 02 引理 2/定理 2） ----
    priors = {"uniform": pt_uniform_prior(), "Q": q_prior}
    for n in PT_PB_NS:
        pb = pt_pb_details(t_host, n, F(1, 50), priors)
        good_ok = pb["prob_good"] >= F(9, 10)
        ex_ok = all(pb["stats"][nm]["max_excess_on_good"] <= 0 for nm in priors)
        ex_t = all(pb["stats"][nm]["max_excess_tight_all"] <= 0 for nm in priors)
        eta_min_ok = all(pb["eta_minimal"].values())
        adv_ok = (pb["adv_excess_max"] <= 0) and pb["adv_tight_attained"]
        ok = chk.check(
            "PT 自洽精确并界 n={}: P(E)>=9/10；E 上 R_Gibbs <= Rhat_Gibbs+eta_max（两个先验）；eta_h 为最小可行 d/n；对抗后验紧界 ≤0 且取等".format(n),
            good_ok and ex_ok and ex_t and eta_min_ok and adv_ok,
            "eta_max={} P(E)={} max_excess_good={} adv_excess_max={} eta_min_ok={}".format(
                fstr(pb["eta_max"]), fstr(pb["prob_good"]),
                fstr(max(pb["stats"][nm]["max_excess_on_good"] for nm in priors)),
                fstr(pb["adv_excess_max"]), eta_min_ok),
        )
        out["pac_bayes"].append({
            "n": n, "delta_each": fjson(pb["delta_each"]),
            "eta": {h: fjson(pb["eta"][h]) for h in PT_HYP},
            "eta_minimal": pb["eta_minimal"],
            "eta_max": fjson(pb["eta_max"]),
            "eta_max_lt_half": pb["eta_max_lt_half"],
            "eta_max_lt_max_risk": pb["eta_max_lt_max_risk"],
            "prob_good": fjson(pb["prob_good"]),
            "prob_good_lt_1": pb["prob_good_lt_1"],
            "n_good_states": pb["n_good_states"], "n_states": pb["n_states"],
            "adv_excess_max": fjson(pb["adv_excess_max"]),
            "adv_tight_attained": pb["adv_tight_attained"],
            "stats": {nm: {
                "actual_mean": fjson(pb["stats"][nm]["actual_mean"]),
                "rhat_mean": fjson(pb["stats"][nm]["rhat_mean"]),
                "max_excess_on_good": fjson(pb["stats"][nm]["max_excess_on_good"]),
                "max_excess_tight_all": fjson(pb["stats"][nm]["max_excess_tight_all"]),
            } for nm in priors},
            "passed": ok,
        })

    # 非平凡性：n=16 时 eta_max = 5/16 < 1/2 且 P(E) < 1（界不再自动成立）
    pb16 = out["pac_bayes"][-1]
    ok_nt = chk.check(
        "PT 并界非平凡性 n=16：eta_max = 5/16 < 1/2 且 P(E) < 1（此时界不再平凡，max 实际风险=5/8 > eta_max）",
        (pb16["n"] == 16) and (pb16["eta_max"]["exact"] == "5/16") and pb16["eta_max_lt_half"]
        and pb16["eta_max_lt_max_risk"] and pb16["prob_good_lt_1"],
        "eta_max={} P(E)={} prob_good_lt_1={}".format(pb16["eta_max"]["exact"], pb16["prob_good"]["exact"], pb16["prob_good_lt_1"]),
    )
    out["pac_bayes_nontrivial_n16"] = {"passed": ok_nt,
                                       "eta_max": pb16["eta_max"], "prob_good": pb16["prob_good"]}

    # ---- 自洽 transport-prior 界 ----
    for n in (1, 2):
        tp = pt_transport_prior_check(t_host, C, q_prior, n)
        ok = chk.check("PT 自洽 transport-prior 界 n={}: R_t(Gibbs P) <= C*(max w/Z)*R_S(Gibbs Q)（02 引理 1(c) 两次；02 无逐字同式）".format(n),
                       tp["max_excess"] <= 0 and tp["max_excess_transport_only"] <= 0,
                       "max_excess={} max_excess_transport_only={}".format(
                           fstr(tp["max_excess"]), fstr(tp["max_excess_transport_only"])))
        out["transport_prior_bound"].append({
            "n": n, "C": fjson(tp["C"]), "R_S_Gibbs_Q": fjson(tp["R_S_Gibbs_Q"]),
            "max_excess": fjson(tp["max_excess"]),
            "max_excess_transport_only": fjson(tp["max_excess_transport_only"]),
            "bound_min": fjson(tp["bound_min"]), "bound_max": fjson(tp["bound_max"]),
            "passed": ok,
        })

    # ---- 阈值族：02 猜想 1（真实 Delta 符号翻转）与 02 命题 3(b)（证书边际） ----
    fam = {"lam_grid": [], "thresholds": {}, "negative_example": {}}
    grid_lam = [F(0), F(1, 4), F(1, 2), F(3, 4), F(1), F(5, 4), F(3, 2), F(2), F(5, 2), F(3), F(7, 2), F(4)]
    for n in (0, 1, 2):
        row = []
        for lam in grid_lam:
            d, eu, eq, _ = pt_delta_gibbs(n, lam)
            row.append({"lam": fjson(lam), "C": fjson(pt_density_ratio(pt_target_dist(lam))),
                        "Delta": fjson(d)})
        fam["lam_grid"].append({"n": n, "rows": row})

    def delta0_formula(lam):
        return (F(4776) - F(1275) * F(lam)) / F(40100)

    ok_formula = all(delta0_formula(lam) == pt_delta_gibbs(0, lam)[0] for lam in grid_lam)
    lam_star = F(1592, 425)
    ok_star = (delta0_formula(lam_star) == 0) and (pt_delta_gibbs(0, F(1592, 425))[0] == 0)
    chk.check("PT 阈值(02 猜想 1 的有限精确实例) n=0：Delta_0(lam) = (4776 - 1275*lam)/40100 > 0 当且仅当 lam < lam*，lam*=1592/425",
              ok_formula and ok_star and (delta0_formula(F(1, 10)) > 0) and (delta0_formula(F(4)) < 0),
              "lam*={} Delta_0(lam*)=0 Delta_0(0)={} Delta_0(4)={}".format(
                  fstr(lam_star), fstr(delta0_formula(F(0))), fstr(delta0_formula(F(4)))))
    fam["thresholds"]["n0"] = {
        "formula": "Delta_0(lam) = (4776 - 1275*lam)/40100",
        "exact_threshold": fjson(lam_star),
        "density_ratio_at_threshold": fjson(pt_density_ratio(pt_target_dist(lam_star))),
        "delta_at_0": fjson(delta0_formula(F(0))), "delta_at_4": fjson(delta0_formula(F(4))),
        "formula_matches_grid": ok_formula,
        "label": "02 猜想 1（真实 Delta 符号翻转）的有限精确实例；不是 02 命题 3(b) 的证书边际阈值（见 certificate_margin_02prop3b）。",
    }

    def bisect_delta(n, lo=F(0), hi=F(4), iters=28):
        dlo = pt_delta_gibbs(n, lo)[0]
        dhi = pt_delta_gibbs(n, hi)[0]
        if dlo <= 0:
            return {"crossing": "none_at_lo", "delta_lo": fjson(dlo)}
        if dhi > 0:
            return {"crossing": "none_in_domain", "delta_lo": fjson(dlo), "delta_hi": fjson(dhi)}
        for _ in range(iters):
            mid = (lo + hi) / 2
            if pt_delta_gibbs(n, mid)[0] > 0:
                lo = mid
            else:
                hi = mid
        return {"crossing": "bracket", "lo": fjson(lo), "hi": fjson(hi),
                "delta_lo": fjson(pt_delta_gibbs(n, lo)[0]), "delta_hi": fjson(pt_delta_gibbs(n, hi)[0]),
                "approx": round(float((lo + hi) / 2), 8)}

    for n in (1, 2):
        fam["thresholds"]["n{}".format(n)] = bisect_delta(n)

    d4, eu4, eq4, _ = pt_delta_gibbs(0, F(4))
    ok_neg = d4 < 0
    chk.check("PT 退化例 lam=4, n=0：Delta_0(4) = -81/10025 < 0（负迁移；T1 成立但先验失配）", ok_neg and (d4 == F(-81, 10025)),
              "Delta_0(4)={}".format(fstr(d4)))
    fam["negative_example"] = {
        "lam": fjson(F(4)), "n": 0, "E_uniform": fjson(eu4), "E_Q": fjson(eq4), "Delta": fjson(d4),
        "C": fjson(pt_density_ratio(pt_target_dist(F(4)))),
        "passed": ok_neg,
    }
    out["threshold_family"] = fam

    # ---- 02 命题 3(b)：证书边际 M_B := b0 - r_S/eps_B，eps_B* := r_S/b0 ----
    r_s_q = sum(q_prior[h] * rmap_s[h] for h in PT_HYP)
    cm = {}
    cm_rows = []
    eq_ok = True
    for lam in grid_lam:
        c = pt_certificate_margin(lam, PT_B0, r_s_q)
        eq_ok = eq_ok and pt_certificate_ok(c["b0"], c["r_s"], c["eps_B"]) and ((c["M_B"] > 0) == (c["eps_B"] > c["eps_star"]))
        cm_rows.append({"lam": fjson(lam), "eps_B": fjson(c["eps_B"]), "eps_star": fjson(c["eps_star"]),
                        "M_B": fjson(c["M_B"]), "M_B_positive": bool(c["M_B"] > 0)})
    c_half = pt_certificate_margin(F(1, 2), PT_B0, r_s_q)
    c_one = pt_certificate_margin(F(1), PT_B0, r_s_q)
    eps_star = r_s_q / PT_B0
    lam_cert = F(2) / eps_star - 2
    c_cert = pt_certificate_margin(lam_cert, PT_B0, r_s_q)
    ok_m1 = chk.check(
        "02 命 3(b) 证书边际（显式映射 b0=41/100, r_S=2333/8020）：M_B = b0 - r_S/eps_B > 0 <=> eps_B > eps_B*=11665/16441（12 点 lam 网格）；lam=1/2 时 M_B=7439/160400>0",
        eq_ok and (r_s_q == F(2333, 8020)) and (eps_star == F(11665, 16441))
        and (c_half["M_B"] == F(7439, 160400)) and (c_half["M_B"] > 0) and (c_one["M_B"] == F(-2113, 80200)),
        "eps*=11665/16441 eps_B(1/2)=4/5 M_B(1/2)=7439/160400 M_B(1)=-2113/80200",
    )
    # 证书阈值 lam_cert：M_B=0；与真实 Delta 翻转阈值 lam*=1592/425 不同；区间 (lam_cert, lam*) 上账本保守（M_B<0 而 Delta>0）
    interval_ok = True
    for lam in (F(1), F(3, 2), F(2)):
        c = pt_certificate_margin(lam, PT_B0, r_s_q)
        d = pt_delta_gibbs(0, lam)[0]
        interval_ok = interval_ok and (lam_cert < lam < lam_star) and (c["M_B"] < 0) and (d > 0)
    ok_m2 = chk.check(
        "02 命 3(b) 证书阈值 lam_cert=9552/11665（M_B=0 精确）!= 真实 Delta 翻转阈值 lam*=1592/425；在 lam in (lam_cert, lam*)（例 lam=1,3/2,2）上 M_B<0 而 Delta_0>0（上界保守，02 命 3(e)）",
        (c_cert["M_B"] == 0) and (c_cert["eps_B"] == eps_star) and (lam_cert == F(9552, 11665))
        and (lam_cert != lam_star) and interval_ok and (lam_star - lam_cert > 0),
        "lam_cert={} M_B(lam_cert)=0 lam*={} gap={}".format(fstr(lam_cert), fstr(lam_star), fstr(lam_star - lam_cert)),
    )
    cm_out = {
        "b0": fjson(PT_B0), "r_s_R_S_Gibbs_Q": fjson(r_s_q), "eps_star": fjson(eps_star),
        "lam_cert": fjson(lam_cert), "lam_star_real_delta": fjson(lam_star),
        "M_B_at_host": fjson(c_half["M_B"]), "M_B_at_lam1": fjson(c_one["M_B"]),
        "rows": cm_rows, "equivalence_ok": bool(eq_ok),
        "passed_margin": ok_m1, "passed_thresholds_distinct_and_conservative": ok_m2,
        "note": "02 命 3(b) 的证书边际阈值 eps_B*=r_S/b0=11665/16441（lam_cert=9552/11665≈0.8189）与 02 猜想 1 的真实 Delta 翻转阈值 lam*=1592/425≈3.7459 不是同一个量；两者不可互相替代。",
    }
    out["certificate_margin_02prop3b"] = cm_out
    return out


# ===========================================================================
# 3. 制度不变推论（A 的 Proposition 3 / 3'）：公共最优常参 vs 惊讶信号驱动自适应
# ===========================================================================
#
# 三档常参 Theta = {lr1, lr2, lr3}；两个 regime r in {A, B}，等概率 i.i.d.；损失表 R[r][theta]。
#   coincident（argmin 重合）：R_A = (6, 2, 9),  R_B = (8, 4, 7)  -> lr2 公共最优，oracle gap = 0
#   separated（最优分离）  ：R_A = (5, 2, 10), R_B = (10, 8, 3) -> A: lr2, B: lr3；oracle gap g = 5/2
# 信号：s in {A, B}，P(s=r | r) = q，P(s!=r | r) = 1-q（对称二元信道，q in [1/2, 1]）。
# 自适应策略 = 规则 phi: {A,B} -> Theta：
#   Gain(phi, q) = E[R_r(theta*)] - E[R_r(phi(s))]，E[loss] = 1/2 E_{r,s}[R_r(phi(s))]。
# 精确结论：separated 时 max_phi Gain = max(0, (13q - 8)/2)，阈值 q* = 8/13；
#   coincident 时对一切 phi, q 有 Gain <= 0，且唯一 argmin 规则为 phi ≡ lr2。
# 二次损失版：R_r(theta) = (theta - mu_r)^2，mu_A=1, mu_B=2：
#   Gain(q) = (mu_A - mu_B)^2 (q - 1/2)^2；mu_A=mu_B 时 Gain ≡ 0。
# ===========================================================================

II_THETA = ("lr1", "lr2", "lr3")
II_COINC = {"A": {"lr1": F(6), "lr2": F(2), "lr3": F(9)},
            "B": {"lr1": F(8), "lr2": F(4), "lr3": F(7)}}
II_SEP = {"A": {"lr1": F(5), "lr2": F(2), "lr3": F(10)},
          "B": {"lr1": F(10), "lr2": F(8), "lr3": F(3)}}


def ii_const_best(R):
    avg = {t: (R["A"][t] + R["B"][t]) / 2 for t in II_THETA}
    best_val = min(avg.values())
    best = [t for t in II_THETA if avg[t] == best_val]
    return best, best_val, avg


def ii_rule_space():
    return [{"A": a, "B": b} for a in II_THETA for b in II_THETA]


def ii_rule_tuple(phi):
    return (phi["A"], phi["B"])


def ii_rule_loss(R, phi, q):
    la = q * R["A"][phi["A"]] + (1 - q) * R["A"][phi["B"]]
    lb = (1 - q) * R["B"][phi["A"]] + q * R["B"][phi["B"]]
    return (la + lb) / 2


def ii_best_rule(R, q):
    rules = ii_rule_space()
    vals = [(ii_rule_loss(R, phi, q), phi) for phi in rules]
    best_val = min(v for v, _ in vals)
    best = [phi for v, phi in vals if v == best_val]
    return best_val, best


def ii_argmin_rules(R, q):
    """规则空间上的全部精确 argmin 规则。"""
    losses = [(ii_rule_loss(R, phi, q), ii_rule_tuple(phi)) for phi in ii_rule_space()]
    mn = min(v for v, _ in losses)
    return mn, [t for v, t in losses if v == mn]


def ii_policy_enum_T2(R, q, delay=False):
    """T=2 的精确策略枚举。

    非延迟：theta_1 = phi1(s1)（3^2=9 种），theta_2 = phi2(s1, s2)（3^4=81 种） -> 729 个确定性策略。
    延迟(d=1)：theta_1 为常数（3 种），theta_2 = phi2(s1)（9 种） -> 27 个确定性策略。
    返回 (min 期望总损失, 全部策略的期望总损失列表)。
    """
    regimes = ("A", "B")
    signals = ("A", "B")

    def psig(s, r):
        return q if s == r else 1 - q

    paths = []
    for r1 in regimes:
        for s1 in signals:
            for r2 in regimes:
                for s2 in signals:
                    pr = F(1, 2) * psig(s1, r1) * F(1, 2) * psig(s2, r2)
                    if pr:
                        paths.append((r1, s1, r2, s2, pr))

    if delay:
        vals = []
        for t1 in II_THETA:
            for c0 in II_THETA:
                for c1 in II_THETA:
                    phi2 = {("A",): c0, ("B",): c1}
                    tot = F(0)
                    for r1, s1, r2, s2, pr in paths:
                        tot += pr * (R[r1][t1] + R[r2][phi2[(s1,)]])
                    vals.append(tot)
        return min(vals), vals
    vals = []
    for a0 in II_THETA:
        for a1 in II_THETA:
            phi1 = {"A": a0, "B": a1}
            for b0 in II_THETA:
                for b1 in II_THETA:
                    for b2 in II_THETA:
                        for b3 in II_THETA:
                            phi2 = {("A", "A"): b0, ("A", "B"): b1, ("B", "A"): b2, ("B", "B"): b3}
                            tot = F(0)
                            for r1, s1, r2, s2, pr in paths:
                                tot += pr * (R[r1][phi1[s1]] + R[r2][phi2[(s1, s2)]])
                            vals.append(tot)
    return min(vals), vals


def ii_quadratic(q, mu_a=F(1), mu_b=F(2)):
    """二次损失 R_r(theta) = (theta - mu_r)^2 的精确比较。"""
    th_star = (mu_a + mu_b) / 2
    grid = [F(1), F(5, 4), F(3, 2), F(7, 4), F(2)]
    const_vals = {t: (F(1, 2) * ((t - mu_a) ** 2 + (t - mu_b) ** 2)) for t in grid}
    const_best_val = min(const_vals.values())
    th_a = q * mu_a + (1 - q) * mu_b
    th_b = (1 - q) * mu_a + q * mu_b
    adapt = F(0)
    for r, mu in (("A", mu_a), ("B", mu_b)):
        for s, th in (("A", th_a), ("B", th_b)):
            pr = F(1, 2) * (q if s == r else 1 - q)
            adapt += pr * (th - mu) ** 2
    const_opt_loss = ((mu_a - mu_b) / 2) ** 2
    gain = const_opt_loss - adapt
    formula = ((q - F(1, 2)) ** 2) * ((mu_a - mu_b) ** 2)
    return {
        "q": q, "mu_a": mu_a, "mu_b": mu_b, "theta_star": th_star,
        "const_opt_loss": const_opt_loss, "const_best_on_grid": const_best_val,
        "adaptive_loss": adapt, "gain": gain, "formula_gain": formula,
        "theta_signal_A": th_a, "theta_signal_B": th_b,
    }


def institutional_section(chk):
    out = {"discrete": {}, "quadratic": {}, "T2_enumeration": {}, "delay": {}}
    qs = [F(1, 2), F(3, 4), F(1)]
    # ---- 离散：coincident ----
    best_c, val_c, avg_c = ii_const_best(II_COINC)
    coinc = {"const_best": best_c, "const_best_loss": fjson(val_c),
             "avg": {t: fjson(v) for t, v in avg_c.items()}, "per_q": []}
    for q in qs:
        rules = ii_rule_space()
        losses = {str(phi["A"]) + "/" + str(phi["B"]): ii_rule_loss(II_COINC, phi, q) for phi in rules}
        mn = min(losses.values())
        mx = max(losses.values())
        max_gain = val_c - mn
        mn_r, argmin_tuples = ii_argmin_rules(II_COINC, q)
        unique_opt = (mn_r == val_c) and (argmin_tuples == [("lr2", "lr2")])
        ok = chk.check("II coincident q={}: 所有 9 条信号规则 Gain <= 0（max Gain = 0），且唯一 argmin 规则为 phi ≡ lr2".format(fstr(q)),
                       (max_gain == 0) and (mn == val_c) and unique_opt,
                       "min_loss={} max_loss={} max_gain={} argmin={}".format(
                           fstr(mn), fstr(mx), fstr(max_gain), argmin_tuples))
        coinc["per_q"].append({"q": fjson(q), "min_loss": fjson(mn), "max_loss": fjson(mx),
                               "max_gain": fjson(max_gain), "argmin_rules": argmin_tuples, "passed": ok})
    out["discrete"]["coincident"] = coinc

    # ---- 离散：separated ----
    best_s, val_s, avg_s = ii_const_best(II_SEP)
    oracle = (II_SEP["A"]["lr2"] + II_SEP["B"]["lr3"]) / 2
    sep = {"const_best": best_s, "const_best_loss": fjson(val_s),
           "avg": {t: fjson(v) for t, v in avg_s.items()}, "oracle": fjson(oracle),
           "oracle_gap": fjson(val_s - oracle), "per_q": [], "threshold": fjson(F(8, 13))}
    for q in [F(1, 2), F(5, 13), F(3, 5), F(8, 13), F(3, 4), F(1)]:
        mn, best = ii_best_rule(II_SEP, q)
        gain = val_s - mn
        formula = max(F(0), (13 * q - 8) / 2)
        rules = ii_rule_space()
        all_gains = [val_s - ii_rule_loss(II_SEP, phi, q) for phi in rules]
        ok = chk.check("II separated q={}: max_phi Gain = max(0, (13q-8)/2) 且所有 9 条规则不超出".format(fstr(q)),
                       gain == formula and max(all_gains) == gain,
                       "best_rule={} gain={} formula={}".format(best[0], fstr(gain), fstr(formula)))
        sep["per_q"].append({"q": fjson(q), "min_loss": fjson(mn), "max_gain": fjson(gain),
                             "formula": fjson(formula), "best_rule": best[0],
                             "all_gains": [fjson(g_) for g_ in all_gains], "passed": ok})
    out["discrete"]["separated"] = sep

    # ---- T=2 精确策略枚举（separated / coincident, q=3/4） ----
    for label, R, q in (("separated", II_SEP, F(3, 4)), ("coincident", II_COINC, F(3, 4))):
        _, val_const, _ = ii_const_best(R)
        best_val, vals = ii_policy_enum_T2(R, q)
        n_pol = len(vals)
        per_step_mn, _ = ii_best_rule(R, q)
        total_gain = 2 * val_const - best_val
        per_step_gain = val_const - per_step_mn
        ok = chk.check("II T=2 枚举 {}（{} 个确定性策略）q=3/4：max total Gain = 2 x 每步增益".format(label, n_pol),
                       total_gain == 2 * per_step_gain and n_pol == 729,
                       "const_total={} best_total={} total_gain={} per_step_gain={}".format(
                           fstr(2 * val_const), fstr(best_val), fstr(total_gain), fstr(per_step_gain)))
        out["T2_enumeration"][label] = {
            "q": fjson(q), "n_policies": n_pol, "const_total_loss": fjson(2 * val_const),
            "best_total_loss": fjson(best_val), "max_total_gain": fjson(total_gain),
            "per_step_gain": fjson(per_step_gain), "passed": ok,
        }

    # ---- 延迟 d=1：信号在动作之后才到 -> 无收益 ----
    for label, R, q in (("separated", II_SEP, F(3, 4)), ("separated", II_SEP, F(1))):
        _, val_const, _ = ii_const_best(R)
        best_val, vals = ii_policy_enum_T2(R, q, delay=True)
        gain = 2 * val_const - best_val
        ok = chk.check("II 延迟 d=1 {} q={}（{} 个策略）：max Gain = 0".format(label, fstr(q), len(vals)),
                       gain == 0, "best_total={} const_total={} gain={}".format(fstr(best_val), fstr(2 * val_const), fstr(gain)))
        out["delay"]["{}_q{}".format(label, fstr(q))] = {
            "q": fjson(q), "n_policies": len(vals), "best_total_loss": fjson(best_val),
            "const_total_loss": fjson(2 * val_const), "max_gain": fjson(gain), "passed": ok,
        }

    # ---- 二次损失 ----
    quad = {"rows": [], "coincident": {}}
    for q in [F(1, 2), F(3, 4), F(1)]:
        r = ii_quadratic(q)
        ok = chk.check("II 二次损失 q={}: Gain = (muA-muB)^2 (q-1/2)^2，常数最优在 theta*=3/2".format(fstr(q)),
                       r["gain"] == r["formula_gain"] and r["const_opt_loss"] == F(1, 4)
                       and r["const_best_on_grid"] == r["const_opt_loss"],
                       "gain={} formula={}".format(fstr(r["gain"]), fstr(r["formula_gain"])))
        quad["rows"].append({
            "q": fjson(q), "const_opt_loss": fjson(r["const_opt_loss"]),
            "adaptive_loss": fjson(r["adaptive_loss"]), "gain": fjson(r["gain"]),
            "formula_gain": fjson(r["formula_gain"]), "theta_star": fjson(r["theta_star"]),
            "theta_signal_A": fjson(r["theta_signal_A"]), "theta_signal_B": fjson(r["theta_signal_B"]),
            "passed": ok,
        })
    r_eq = ii_quadratic(F(3, 4), F(3, 2), F(3, 2))
    ok_eq = r_eq["gain"] == 0 and r_eq["formula_gain"] == 0
    chk.check("II 二次损失 coincident（muA=muB=3/2）：任意 q 下 Gain = 0", ok_eq,
              "gain={}".format(fstr(r_eq["gain"])))
    quad["coincident"] = {"q": fjson(F(3, 4)), "gain": fjson(r_eq["gain"]),
                          "const_opt_loss": fjson(r_eq["const_opt_loss"]),
                          "adaptive_loss": fjson(r_eq["adaptive_loss"]), "passed": ok_eq}
    out["quadratic"] = quad
    return out


# ===========================================================================
# 4. 谱系"接受闸门收益玩具"（自洽；G=3；带闸门 vs 无验证）
# ===========================================================================
#
# 【口径（统一，V2 修订）】世界链 w_1..w_{G+1}；第 j 代包 P_j 针对组件 d_j，
#   被接受后就作用在之后每个世界 w_g（g > j）。
#   一个被接受的真包 v_j = +u 在每个后面世界贡献增益 u；噪声包 v_j = -w 贡献 -w。
#   第 g 代在世界 w_{g+1} 上的增益：  gamma_g := sum_{j <= g} v_j A_j
#   累计：                            Gamma_G := sum_{g=1..G} gamma_g = sum_{j=1..G} (G - j + 1) v_j A_j
#   （A_j in {0,1} 为第 j 代包的接受指示；复利权重 (G, G-1, ..., 1) 是累计权重，不是单代权重。）
# 包的验证：k = 4 个验证用例，测得平均改善 > delta = 1/2 才接受（即改善 >= 3 个）；
#   P_accept|T = P(Bin(4,3/4) >= 3) = 189/256（power）；P_accept|N = P(Bin(4,1/4) >= 3) = 13/256（alpha）。
# 无验证：A_j = 1（全部接受）。
#
# 本玩具**不检验** 03 的定理 2 (E7)/(E8)、03 Lemma 2 的 soundness、03 Def 5 的 gamma_g（见 d4_margin_facts：
# 03 的 D4 闸门要求 delta + c_m，c_4 > 7/5 => 阈值 > 19/10 > 1 = 本玩具 u，用它一个真包都不会被接受）。
# ===========================================================================

LIN_G = 3
LIN_K = 4
LIN_DELTA = F(1, 2)
LIN_PT = F(3, 4)
LIN_PN = F(1, 4)
LIN_U = F(1)
LIN_W = F(3)


def lin_binom(k, p):
    return {j: comb(k, j) * p ** j * (1 - p) ** (k - j) for j in range(k + 1)}


def lin_accept_prob(p, delta=LIN_DELTA, k=LIN_K):
    d = lin_binom(k, p)
    acc = sum(pr for j, pr in d.items() if F(j, k) > F(delta))
    return acc, d


def lin_weights(G=LIN_G):
    """累计权重 w_j = G - j + 1（j=1..G）。"""
    return [G - j + 1 for j in range(1, G + 1)]


def lin_gate_expectation(types, G=LIN_G, delta=LIN_DELTA):
    """types: 长度 G 的列表，元素 'T' 或 'N'。

    返回 dict：
      weights       累计权重 w_j = G-j+1
      raw_v         每个包的每世界贡献 v_j = +u (T) 或 -w (N)
      values        累计权重 * v_j（Gamma_G = sum values_j * A_j）
      gamma_means   逐代期望增益 E[gamma_g] = sum_{j<=g} v_j a_j（gamma_g 为 w_{g+1} 上的增益）
      expectation   E[Gamma_G]，由 2^G 接受模式 DP 精确给出
      expectation_direct  同一量的直接枚举（对 X_j in {0..k}^G 的 125 项）
      no_gate_gamma 无验证时 Gamma_G = sum values_j
      dist          接受模式导出的 Gamma 分布
      accept_probs  {a_j}
    """
    weights = lin_weights(G)
    pa_t, _ = lin_accept_prob(LIN_PT, delta)
    pa_n, _ = lin_accept_prob(LIN_PN, delta)
    raw_v = [LIN_U if ty == "T" else -LIN_W for ty in types]
    acc_probs = [pa_t if ty == "T" else pa_n for ty in types]
    values = [raw_v[i] * weights[i] for i in range(G)]
    gamma_means = []
    for g in range(1, G + 1):
        gamma_means.append(sum(raw_v[j] * acc_probs[j] for j in range(g)))
    # 分布：对全部 2^G 个接受模式
    dp = {F(0): F(1)}
    for v, a in zip(values, acc_probs):
        nxt = {}
        for s, pr in dp.items():
            nxt[s] = nxt.get(s, F(0)) + pr * (1 - a)
            nxt[s + v] = nxt.get(s + v, F(0)) + pr * a
        dp = nxt
    exp = sum(s * pr for s, pr in dp.items())
    # 直接对 X_1..X_G in {0..k}^G 枚举复核
    pmf_t = lin_binom(LIN_K, LIN_PT)
    pmf_n = lin_binom(LIN_K, LIN_PN)
    exp_direct = F(0)
    combos = [((), F(1))]
    for ty in types:
        pmf = pmf_t if ty == "T" else pmf_n
        combos = [(xs + (x,), pr * pmf[x]) for xs, pr in combos for x in range(LIN_K + 1)]
    for xs, pr in combos:
        gam = F(0)
        for x, v in zip(xs, values):
            if F(x, LIN_K) > delta:
                gam += v
        exp_direct += pr * gam
    no_gate = sum(values)
    p_pos = sum(pr for s, pr in dp.items() if s > 0)
    p_zero = dp.get(F(0), F(0))
    return {
        "types": list(types), "weights": weights, "raw_v": raw_v, "values": values,
        "accept_probs": acc_probs, "gamma_means": gamma_means,
        "expectation": exp, "expectation_direct": exp_direct, "no_gate_gamma": no_gate,
        "dist": dp, "prob_positive": p_pos, "prob_zero": p_zero, "G": G,
    }


def lin_pattern_gamma(mask, raw_v, G=LIN_G):
    """按接受模式 mask（位 i 表示 A_{i+1}）算 (gamma_1..gamma_G, Gamma_G)。

    gamma_g := sum_{j<=g} v_j A_j；Gamma_G = sum_g gamma_g = sum_j (G-j+1) v_j A_j。
    """
    acc = [(mask >> (G - 1 - i)) & 1 for i in range(G)]
    weights = lin_weights(G)
    gammas = []
    running = F(0)
    for g in range(G):
        running = running + raw_v[g] * acc[g]
        gammas.append(running)
    gamma_total = sum(gammas)
    gamma_weighted = sum(raw_v[j] * weights[j] * acc[j] for j in range(G))
    return gammas, gamma_total, gamma_weighted


def lin_saturation(rho=F(1, 2), Gmax=8, noise_even=False, noise_all=False):
    """逐代增益 gamma_g（w_{g+1} 上）与累计 Gamma_g。

    无噪声：v_j = rho^{j-1}（递减）；噪声包：v_j = -w。
    统一口径：gamma_g = sum_{j<=g} v_j A_j（A_j=1 无验证）；Gamma_g = sum_{i<=g} gamma_i。
    """
    rows = []
    gamma_cum = F(0)
    running = F(0)
    for j in range(1, Gmax + 1):
        if noise_all:
            vj = -LIN_W
        elif noise_even and j % 2 == 0:
            vj = -LIN_W
        else:
            vj = F(rho) ** (j - 1)
        running = running + vj                    # gamma_g = sum_{k<=g} v_k
        gamma_g = running
        gamma_cum += gamma_g
        rows.append({"g": j, "gamma_g": gamma_g, "cum_gamma": gamma_cum})
    limit = F(1) / (1 - F(rho)) if (not noise_all and not noise_even and F(rho) < 1) else None
    return {"rho": F(rho), "Gmax": Gmax, "rows": rows, "limit_gamma": limit}


def lin_saturation_predicate(gamma_seq, rho, gmax):
    """饱和谓词：rho in (0,1)，gamma_g 单调不减、<= 1/(1-rho)，末项等于 (1-rho^gmax)/(1-rho)，
    且距极限恰为 rho^gmax/(1-rho)（严格小于极限）。rho <= 0 或 rho >= 1 直接 False。"""
    rho = F(rho)
    if not (F(0) < rho < F(1)):
        return False
    if len(gamma_seq) != gmax:
        return False
    limit = F(1) / (1 - rho)
    mono = all(gamma_seq[i] <= gamma_seq[i + 1] for i in range(len(gamma_seq) - 1))
    bounded = all(g <= limit for g in gamma_seq)
    exact = gamma_seq[-1] == (1 - rho ** gmax) / (1 - rho)
    gap = (limit - gamma_seq[-1] == rho ** gmax / (1 - rho))
    return bool(mono and bounded and exact and gap)


def d4_margin_facts(G=3, alpha=F(1, 20), m=4, delta=F(1, 2), u=LIN_U):
    """03 的 D4 闸门所需余量 c_m = sqrt(2 ln(G/alpha)/m) 的纯有理下界比较（用于说明本玩具≠03 定理 2 的实例）。

    c_m^2 = 2 ln(60)/4 = ln(60)/2；用 e < 11/4（级数 Σ_{n<=7}1/n! + 1/(7*7!) < 2.719 < 11/4）
    => e^4 < (11/4)^4 = 14641/256 < 60 => ln 60 > 4 => c_m^2 > 2 => c_m > sqrt(2) > 7/5（(7/5)^2 = 49/25 < 2）
    => delta + c_m > 1/2 + 7/5 = 19/10 > 1 = u（本玩具真包每世界增益）。
    """
    e_upper = F(11, 4)
    e4_upper = e_upper ** 4
    ok1 = e4_upper < 60
    ok2 = F(7, 5) ** 2 < 2
    lower = F(delta) + F(7, 5)
    return {
        "G": G, "alpha": F(alpha), "m": m,
        "e_upper": e_upper, "e4_upper": e4_upper, "e4_upper_lt_60": bool(ok1),
        "sqrt2_gt_7_5": bool(ok2),
        "c_m_lower_bound": F(7, 5), "d4_threshold_lower_bound": lower,
        "toy_true_gain_u": F(u),
        "d4_threshold_exceeds_true_gain": bool(ok1 and ok2 and lower > F(u)),
        "alpha_union_proxy": F(13, 256), "alpha_over_G": F(1, 60),
        "toy_alpha_exceeds_alpha_over_G": F(13, 256) > F(1, 60),
    }


def lin_zero_transfer_history(hist_lens=(1, 2, 3), m=2):
    """多代零迁移检查：第 g 代承接器可条件于前 g 代源样本的完整历史（E_g = D_S^{(1..g)}），
    逐代 eps=0 时每个历史的 L_0 = L_1（tau=0）=> 最大 gamma_g = 0；累计 Gamma_3 <= 0。

    对 g=1..len 构造历史分布的乘积（每代 m=2 样本，Z^2 共 16 值），用 DP 枚举"按历史行动"的承接器族；
    返回每代的 (tau_hist, g_max)。
    """
    t0, t1 = zt_target_worlds()
    r0 = (zt_risk(t0, "h0"), zt_risk(t0, "h1"))
    r1 = (zt_risk(t1, "h0"), zt_risk(t1, "h1"))
    base0, base1 = zt_baseline_minimax_mixed(r0, r1)[2], zt_baseline_minimax_mixed(r0, r1)[3]
    ps0, ps1 = zt_source_worlds(F(0))
    l0_1 = dist_product(ps0, m)
    l1_1 = dist_product(ps1, m)
    out = []
    for g in hist_lens:
        # 历史 = g 代样本拼接：分布为乘积，支撑（去零后）只有单点 (z0,z0)^g
        hist0 = {(): F(1)}
        hist1 = {(): F(1)}
        for _ in range(g):
            n0 = {}
            for k, v in hist0.items():
                for t, p in l0_1.items():
                    if p:
                        n0[k + t] = n0.get(k + t, F(0)) + v * p
            hist0 = n0
            n1 = {}
            for k, v in hist1.items():
                for t, p in l1_1.items():
                    if p:
                        n1[k + t] = n1.get(k + t, F(0)) + v * p
            hist1 = n1
        tau_hist = dist_tv(hist0, hist1)
        cells = [(hist0.get(k, F(0)), hist1.get(k, F(0))) for k in set(hist0) | set(hist1)]
        gmax, gmin = receiver_gain_max_closed(base0, base1, cells, r0, r1)
        out.append({"g": g, "tau_hist": tau_hist, "g_max": gmax, "g_min": gmin})
    return out


def lineage_section(chk, sat_rho=F(1, 2), sat_gmax=8):
    """谱系接受闸门收益玩具（自洽；不检验 03 定理 2 / Lemma 2 / Def 5）。

    sat_rho / sat_gmax 供敏感性（负向）测试注入：正常 sat_rho=1/2；sat_rho=2 (>1) 时饱和谓词必须为 False。
    """
    out = {"gate_params": {}, "scenarios": [], "saturation": {}, "lineage_zero_transfer": {},
           "cost_threshold": {}, "d4_margin": {}, "scope_note": "自洽接受闸门收益玩具；不检验 03 定理 2 (E7)/(E8)、Lemma 2 soundness、Def 5 的 gamma_g。"}
    pa_t, dist_t = lin_accept_prob(LIN_PT)
    pa_n, dist_n = lin_accept_prob(LIN_PN)
    weights = lin_weights(LIN_G)
    certified = sum(F(w) for w in weights) * LIN_DELTA
    out["gate_params"] = {
        "G": LIN_G, "k": LIN_K, "delta": fjson(LIN_DELTA), "p_true": fjson(LIN_PT), "p_noise": fjson(LIN_PN),
        "accept_prob_true_power": fjson(pa_t), "type1_alpha": fjson(pa_n),
        "beta": fjson(1 - pa_t), "weights": weights,
        "certified_margin_sum": fjson(F(certified)),
        "binom_true": jmap(dist_t), "binom_noise": jmap(dist_n),
    }
    chk.check("LIN 闸门参数：power = 189/256, alpha = 13/256（delta=1/2, k=4）",
              pa_t == F(189, 256) and pa_n == F(13, 256),
              "power={} alpha={}".format(fstr(pa_t), fstr(pa_n)))

    # ---- 情景 (a) 带闸门 + 全真包 ----
    res_ttt = lin_gate_expectation(("T", "T", "T"))
    e_ttt = res_ttt["expectation"]
    sum_gamma_means = sum(res_ttt["gamma_means"])
    ok_ttt = chk.check(
        "LIN 带闸门 全真包 G=3：E[Gamma_3] = 567/128 = 6*power，且 = sum_g E[gamma_g]（gamma_g = sum_{j<=g} v_j A_j 的期望），直接枚举复核一致",
        (e_ttt == F(567, 128)) and (res_ttt["expectation_direct"] == e_ttt) and (sum_gamma_means == e_ttt)
        and (res_ttt["gamma_means"] == [F(189, 256), F(378, 256), F(567, 256)]),
        "E={} direct={} gamma_means={} sum={}".format(
            fstr(e_ttt), fstr(res_ttt["expectation_direct"]),
            [fstr(g) for g in res_ttt["gamma_means"]], fstr(sum_gamma_means)),
    )
    # 逐接受模式：Gamma(pattern) = sum_g gamma_g(pattern) = sum_j w_j v_j A_j；且 8 个模式的 Gamma 集合 == DP 分布支撑
    pattern_vals = {}
    pattern_identity_ok = True
    for mask in range(1 << LIN_G):
        gammas, g_tot, g_weighted = lin_pattern_gamma(mask, res_ttt["raw_v"], LIN_G)
        pattern_vals[mask] = g_tot
        if g_tot != g_weighted:
            pattern_identity_ok = False
    support_match = set(pattern_vals.values()) == set(res_ttt["dist"].keys())
    all_acc_mask = (1 << LIN_G) - 1
    all_acc_gamma = pattern_vals[all_acc_mask]
    ok_pat = chk.check(
        "LIN 带闸门 全真包：逐接受模式 Gamma(pattern) = sum_g gamma_g = sum_j w_j v_j A_j（恒等），8 个模式的 Gamma 集合 == 接受模式 DP 的分布支撑；全接受时 Gamma=6",
        pattern_identity_ok and support_match and (all_acc_gamma == 6),
        "support_match={} all_acc_Gamma={} patterns={}".format(
            support_match, fstr(all_acc_gamma), [fstr(pattern_vals[m]) for m in range(1 << LIN_G)]),
    )
    out["scenarios"].append({
        "name": "gate_all_true", "gate": True, "types": ["T", "T", "T"],
        "E_Gamma": fjson(e_ttt), "E_Gamma_direct_enum": fjson(res_ttt["expectation_direct"]),
        "gamma_means": [fjson(g) for g in res_ttt["gamma_means"]],
        "Gamma_distribution": jmap(res_ttt["dist"]),
        "prob_positive": fjson(res_ttt["prob_positive"]),
        "Gamma_all_accepted": fjson(all_acc_gamma),
        "no_gate_Gamma": fjson(res_ttt["no_gate_gamma"]),
        "passed": bool(ok_ttt and ok_pat),
    })

    # ---- 情景 (b) 带闸门 + 混合（P1 真, P2 噪声, P3 真） ----
    res_tnt = lin_gate_expectation(("T", "N", "T"))
    e_tnt = res_tnt["expectation"]
    e_tnt_formula = F(3) * F(189, 256) + F(2) * F(-3) * F(13, 256) + F(1) * F(189, 256)
    ok_tnt = chk.check(
        "LIN 带闸门 混合(T,N,T)：E[Gamma_3] = 3u*power + 2(-w)*alpha + u*power = 339/128 > 0；直接枚举一致",
        (e_tnt == F(339, 128)) and (e_tnt == e_tnt_formula) and (res_tnt["expectation_direct"] == e_tnt)
        and (sum(res_tnt["gamma_means"]) == e_tnt),
        "E_gate={} formula={} direct={}".format(fstr(e_tnt), fstr(e_tnt_formula), fstr(res_tnt["expectation_direct"])),
    )
    out["scenarios"].append({
        "name": "gate_mixed_TNT", "gate": True, "types": ["T", "N", "T"],
        "E_Gamma": fjson(e_tnt), "E_Gamma_direct_enum": fjson(res_tnt["expectation_direct"]),
        "gamma_means": [fjson(g) for g in res_tnt["gamma_means"]],
        "Gamma_distribution": jmap(res_tnt["dist"]),
        "prob_positive": fjson(res_tnt["prob_positive"]),
        "no_gate_Gamma": fjson(res_tnt["no_gate_gamma"]),
        "passed": bool(ok_tnt),
    })

    # ---- 情景 (c) 带闸门 + 全噪声 ----
    res_nnn = lin_gate_expectation(("N", "N", "N"))
    e_nnn = res_nnn["expectation"]
    ok_nnn = chk.check("LIN 带闸门 全噪声：E[Gamma_3] = -18*alpha = -117/128 < 0；直接枚举一致",
                       (e_nnn == F(-117, 128)) and (e_nnn == F(-18) * F(13, 256)) and (res_nnn["expectation_direct"] == e_nnn),
                       "E_gate={} direct={}".format(fstr(e_nnn), fstr(res_nnn["expectation_direct"])))
    out["scenarios"].append({
        "name": "gate_all_noise", "gate": True, "types": ["N", "N", "N"],
        "E_Gamma": fjson(e_nnn), "E_Gamma_direct_enum": fjson(res_nnn["expectation_direct"]),
        "no_gate_Gamma": fjson(res_nnn["no_gate_gamma"]),
        "passed": bool(ok_nnn),
    })

    # ---- 情景 (d) 无验证：全真 / 混合 / 全噪声（Γ 由 sum(values) 计算，非字面量） ----
    ng_ttt = res_ttt["no_gate_gamma"]
    ng_tnt = res_tnt["no_gate_gamma"]
    ng_nnn = res_nnn["no_gate_gamma"]
    ok_ng = chk.check(
        "LIN 无验证（A_j=1）：全真 Gamma_3 = sum_j w_j u = 6；混合(T,N,T) = 3u-2w+u = -2 <= 0；全噪声 = -18 <= 0",
        (ng_ttt == 6) and (ng_tnt == F(-2)) and (ng_nnn == F(-18)) and (ng_tnt == sum(res_tnt["values"]))
        and (ng_ttt == sum(res_ttt["values"])),
        "all_true={} mixed={} all_noise={}".format(fstr(ng_ttt), fstr(ng_tnt), fstr(ng_nnn)),
    )
    out["scenarios"].append({
        "name": "no_gate_all_true", "gate": False, "types": ["T", "T", "T"],
        "Gamma": fjson(ng_ttt), "passed": bool(ok_ng),
    })
    out["scenarios"].append({
        "name": "no_gate_mixed_TNT", "gate": False, "types": ["T", "N", "T"],
        "Gamma": fjson(ng_tnt), "passed": bool(ok_ng),
    })
    out["scenarios"].append({
        "name": "no_gate_all_noise", "gate": False, "types": ["N", "N", "N"],
        "Gamma": fjson(ng_nnn), "passed": bool(ok_ng),
    })

    # ---- 情景 (e) 饱和（自洽玩具；谓词可被 sat_rho 注入破坏） ----
    sat = lin_saturation(sat_rho, sat_gmax, False, False)
    sat_noise_even = lin_saturation(F(1, 2), 6, True, False)
    sat_noise_all = lin_saturation(F(1, 2), 6, False, True)
    gamma_seq = [r["gamma_g"] for r in sat["rows"]]
    ok_sat = lin_saturation_predicate(gamma_seq, sat_rho, sat_gmax)
    chk.check("LIN 饱和（无验证、递减收益 rho={}）：gamma_g 单调不减且 <= 1/(1-rho)，末项达精确值 (1-rho^G)/(1-rho)，极限 1/(1-rho)；对数约束只记录不主张".format(fstr(sat_rho)),
              ok_sat,
              "gamma_seq={} last={} limit={}".format(
                  [fstr(g) for g in gamma_seq], fstr(gamma_seq[-1]),
                  fstr(sat["limit_gamma"]) if sat["limit_gamma"] is not None else "None"))
    ne_seq = [r["gamma_g"] for r in sat_noise_even["rows"]]
    ne_mono = all(ne_seq[i] <= ne_seq[i + 1] for i in range(len(ne_seq) - 1))
    na_seq = [r["gamma_g"] for r in sat_noise_all["rows"]]
    na_expected = [F(-3) * F(g) for g in range(1, 7)]
    ok_nc = chk.check(
        "LIN 无验证 + 噪声包：隔代噪声 6 代累计 Gamma_6 = -159/8 < 0 且序列非单调；全噪声 gamma_g = -3g、Gamma_6 = -63 <= 0",
        (sat_noise_even["rows"][-1]["cum_gamma"] == F(-159, 8)) and (not ne_mono)
        and (na_seq == na_expected) and (sat_noise_all["rows"][-1]["cum_gamma"] == F(-63))
        and (sat_noise_even["rows"][-1]["cum_gamma"] < 0) and (sat_noise_all["rows"][-1]["cum_gamma"] < 0),
        "even_gamma={} even_cum6={} all_gamma={} all_cum6={}".format(
            [fstr(g) for g in ne_seq], fstr(sat_noise_even["rows"][-1]["cum_gamma"]),
            [fstr(g) for g in na_seq], fstr(sat_noise_all["rows"][-1]["cum_gamma"])),
    )
    out["saturation"] = {
        "sat_rho": fjson(sat_rho), "sat_gmax": sat_gmax,
        "limit_gamma": fjson(sat["limit_gamma"]) if sat["limit_gamma"] is not None else None,
        "rows": [{"g": r["g"], "gamma_g": fjson(r["gamma_g"]), "cum_gamma": fjson(r["cum_gamma"])} for r in sat["rows"]],
        "noise_even_rows": [{"g": r["g"], "gamma_g": fjson(r["gamma_g"]), "cum_gamma": fjson(r["cum_gamma"])}
                            for r in sat_noise_even["rows"]],
        "noise_all_rows": [{"g": r["g"], "gamma_g": fjson(r["gamma_g"]), "cum_gamma": fjson(r["cum_gamma"])}
                           for r in sat_noise_all["rows"]],
        "saturation_predicate": bool(ok_sat),
    }

    # ---- 情景 (f) 多代零迁移（历史条件下的承接器族；Conjecture 1 前半的玩具） ----
    hist_rows = lin_zero_transfer_history((1, 2, 3), m=2)
    ok_hist = all((r["tau_hist"] == 0) and (r["g_max"] == 0) for r in hist_rows)
    gamma_cum_max = sum(r["g_max"] for r in hist_rows)
    chk.check(
        "LIN 多代零迁移（逐代 eps_g=0，承接器可条件于前 g 代源样本历史 g=1,2,3）：tau_hist = 0、逐代 g_max = 0 => Gamma_3 <= 0",
        ok_hist and (gamma_cum_max == 0),
        "rows={}".format([(r["g"], fstr(r["tau_hist"]), fstr(r["g_max"])) for r in hist_rows]),
    )
    out["lineage_zero_transfer"] = {
        "rows": [{"g": r["g"], "tau_hist": fjson(r["tau_hist"]), "g_max": fjson(r["g_max"])} for r in hist_rows],
        "Gamma_3_max": fjson(gamma_cum_max),
        "note": "历史 = 前 g 代各 m=2 个源样本拼接（分布乘积）；eps=0 时每代 L_0 = L_1，tau_hist=0。",
    }

    # ---- 成本阈值（"当且仅当"由符号检验，不写死） ----
    c_star = e_ttt / LIN_G
    c_net_samples = [F(0), c_star - F(1, 100), c_star, c_star + F(1, 100)]
    ok_ttt_iff = all(((e_ttt - LIN_G * c) > 0) == (c < c_star) for c in c_net_samples)
    ok_mixed_iff = all(((e_tnt - LIN_G * c) > 0) == (c < e_tnt / LIN_G) for c in
                       [F(0), e_tnt / LIN_G - F(1, 100), e_tnt / LIN_G, e_tnt / LIN_G + F(1, 100)])
    ok_nogate_neg = all((ng_tnt - LIN_G * c) < 0 for c in (F(0), F(1), F(10), F(100)))
    ok_cost = chk.check(
        "LIN 成本阈值（净增益 = E[Gamma] - 3c）：带闸门全真 c* = 189/128（净>0 ⇔ c<c*，4 点符号检验）；混合 c* = 113/128；无验证混合对任意 c>=0 净<0",
        ok_ttt_iff and ok_mixed_iff and ok_nogate_neg and (c_star == F(189, 128)) and (e_tnt / LIN_G == F(113, 128)),
        "c*_all_true={} c*_mixed={} no_gate_mixed_at_c0={}".format(fstr(c_star), fstr(e_tnt / LIN_G), fstr(ng_tnt)),
    )
    out["cost_threshold"] = {
        "c_star_gate_all_true": fjson(c_star),
        "c_star_gate_mixed_TNT": fjson(e_tnt / LIN_G),
        "no_gate_mixed_at_c0": fjson(ng_tnt),
        "iff_verified_samples": len(c_net_samples),
        "passed": bool(ok_cost),
    }

    # ---- D4 余量比较（说明本玩具不是 03 定理 2 实例；纯有理推导） ----
    d4 = d4_margin_facts()
    ok_d4 = chk.check(
        "LIN 范围界定：03 的 D4 闸门阈值 delta + c_4 > 1/2 + 7/5 = 19/10 > 1 = u（纯有理：e<11/4 => e^4<60 => c_4>sqrt2>7/5）=> 用 D4 零接受；本玩具 alpha=13/256 > alpha/G=1/60",
        d4["d4_threshold_exceeds_true_gain"] and d4["toy_alpha_exceeds_alpha_over_G"],
        "e4_upper={} < 60; c_m > 7/5; threshold > 19/10 > u=1; alpha=13/256 > 1/60".format(fstr(d4["e4_upper"])),
    )
    d4_out = {k: (fjson(v) if isinstance(v, Fraction) else v) for k, v in d4.items()}
    d4_out["passed"] = bool(ok_d4)
    out["d4_margin"] = d4_out
    return out


# ===========================================================================
# 5. A 的 Theorem 2（T1 失效负界）：精确小世界核验
# ===========================================================================
#
# 设定：有限 X、二元 Y={0,1}、共享 X 边际 P_X；条件机制 p_S(x), p_t(x)；
#   a_S*(x) := 1[p_S(x) > 1/2]，a_t*(x) := 1[p_t(x) > 1/2]；0-1 损失。
#   Reg := R_t(a_S*) - R_t(a_t*)。
# 命题（01 §2.2）：
#   (1) 恒等式 Reg = sum_x P_X(x) |1 - 2 p_t(x)| 1{(p_S(x)-1/2)(p_t(x)-1/2) < 0}
#   (2) 分歧集 D 上 |p_t - 1/2| >= gamma 且 P_X(D) >= theta => Reg >= 2*gamma*theta（紧例见下）
#   (3) 无边际时 TV 不给出正下界：单点反例 p_S = 1/2 + delta, p_t = 1/2 - eps'
#   (4) Reg <= 2 L TV(P_S,P_t)；以及 R_t(a_S*) - R_S(a_S*) <= TV
#   (5) (N1) 符号一致（P_X(D)=0）=> Reg = 0（即使 TV > 0）
# ===========================================================================

T2_L = F(1)


def t2_action(p):
    return 1 if F(p) > F(1, 2) else 0


def t2_risk(PX, p_cond, a):
    return sum(PX[i] * ((1 - p_cond[i]) if a[i] == 1 else p_cond[i]) for i in range(len(PX)))


def t2_actions(p_cond):
    return [t2_action(p) for p in p_cond]


def t2_tv_joint(PX, p_s, p_t):
    """联合分布 (x,y) 上的 TV（同一 P_X，二元 y）：sum_x P_X(x) |p_s(x) - p_t(x)|。"""
    return sum(PX[i] * abs(p_s[i] - p_t[i]) for i in range(len(PX)))


def t2_divergence_set(p_s, p_t):
    return [i for i in range(len(p_s)) if (p_s[i] - F(1, 2)) * (p_t[i] - F(1, 2)) < 0]


def t2_regret_direct(PX, p_s, p_t):
    a_s = t2_actions(p_s)
    a_t = t2_actions(p_t)
    return t2_risk(PX, p_t, a_s) - t2_risk(PX, p_t, a_t)


def t2_regret_identity(PX, p_s, p_t):
    D = t2_divergence_set(p_s, p_t)
    return sum(PX[i] * abs(1 - 2 * p_t[i]) for i in D)


def theorem2_section(chk):
    out = {"identity_world": {}, "tight_example": {}, "no_margin_counterexample": {},
           "sign_agreement_N1": {}, "upper_bound": {}}
    eps_pairs = []

    # ---- (1)+(2) 4 点世界：恒等式与严格负界 ----
    PX = [F(1, 2), F(1, 4), F(1, 8), F(1, 8)]
    p_s = [F(3, 4), F(3, 4), F(3, 4), F(3, 4)]
    p_t = [F(1, 5), F(3, 10), F(4, 5), F(3, 5)]
    reg = t2_regret_direct(PX, p_s, p_t)
    ident = t2_regret_identity(PX, p_s, p_t)
    D = t2_divergence_set(p_s, p_t)
    theta = sum(PX[i] for i in D)
    gamma = min(F(1, 2) - p_t[i] if p_t[i] < F(1, 2) else p_t[i] - F(1, 2) for i in D)
    ok1 = chk.check(
        "A 定理 2(1) 恒等式（4 点世界）：Reg = R_t(a_S*)-R_t(a_t*) = sum_x P_X |1-2p_t| 1{D}（直接算 vs 恒等式右边）",
        (reg == ident) and (reg == F(2, 5)) and (D == [0, 1]) and (theta == F(3, 4)) and (gamma == F(1, 5)),
        "Reg={} ident={} D={} theta={} gamma={}".format(fstr(reg), fstr(ident), D, fstr(theta), fstr(gamma)),
    )
    ok2 = chk.check(
        "A 定理 2(2) 严格负界：分歧集上 |p_t-1/2| >= gamma=1/5 且 P_X(D)=3/4 >= theta => Reg = 2/5 >= 2*gamma*theta = 3/10",
        (reg >= 2 * gamma * theta) and (2 * gamma * theta == F(3, 10)) and (reg > 0),
        "Reg={} 2*gamma*theta={}".format(fstr(reg), fstr(2 * gamma * theta)),
    )
    out["identity_world"] = {
        "P_X": [fjson(v) for v in PX], "p_S": [fjson(v) for v in p_s], "p_t": [fjson(v) for v in p_t],
        "D": D, "theta": fjson(theta), "gamma": fjson(gamma),
        "Reg_direct": fjson(reg), "Reg_identity_rhs": fjson(ident),
        "two_gamma_theta": fjson(2 * gamma * theta),
        "passed_identity": bool(ok1), "passed_strict_bound": bool(ok2),
    }

    # ---- (2) 紧例：分歧集上 |p_t - 1/2| 恒等于 gamma => Reg = 2*gamma*theta 精确取等 ----
    PX2 = [F(1, 2), F(1, 4), F(1, 4)]
    ps2 = [F(3, 5), F(3, 5), F(3, 5)]
    pt2 = [F(3, 10), F(3, 10), F(4, 5)]
    reg2 = t2_regret_direct(PX2, ps2, pt2)
    ident2 = t2_regret_identity(PX2, ps2, pt2)
    D2 = t2_divergence_set(ps2, pt2)
    th2 = sum(PX2[i] for i in D2)
    gam2 = min(F(1, 2) - pt2[i] if pt2[i] < F(1, 2) else pt2[i] - F(1, 2) for i in D2)
    ok3 = chk.check(
        "A 定理 2(2) 紧例（3 点世界，分歧集上 |p_t-1/2| 恒 = gamma=1/5，theta=3/4）：Reg = 2*gamma*theta = 3/10 精确取等",
        (reg2 == ident2) and (reg2 == 2 * gam2 * th2) and (reg2 == F(3, 10)) and (D2 == [0, 1]),
        "Reg={} gamma={} theta={} 2*gamma*theta={}".format(fstr(reg2), fstr(gam2), fstr(th2), fstr(2 * gam2 * th2)),
    )
    out["tight_example"] = {
        "P_X": [fjson(v) for v in PX2], "p_S": [fjson(v) for v in ps2], "p_t": [fjson(v) for v in pt2],
        "D": D2, "theta": fjson(th2), "gamma": fjson(gam2),
        "Reg": fjson(reg2), "two_gamma_theta": fjson(2 * gam2 * th2), "passed": bool(ok3),
    }

    # ---- (3) 无边际反例：单点 X，p_S = 1/2 + 1/10 = 3/5，p_t = 1/2 - eps' ----
    delta = F(1, 10)
    for eps_p in (F(1, 50), F(1, 100)):
        PXc = [F(1)]
        psc = [F(1, 2) + delta]
        ptc = [F(1, 2) - eps_p]
        regc = t2_regret_direct(PXc, psc, ptc)
        tvc = t2_tv_joint(PXc, psc, ptc)
        eps_pairs.append({"eps_prime": fjson(eps_p), "p_S": fjson(psc[0]), "p_t": fjson(ptc[0]),
                          "Reg": fjson(regc), "TV_joint": fjson(tvc),
                          "two_eps_prime": fjson(2 * eps_p),
                          "abs_pS_minus_pt": fjson(abs(psc[0] - ptc[0])),
                          "legacy_half_abs_diff": fjson(abs(psc[0] - ptc[0]) / 2),
                          "Reg_over_TV": fjson(regc / tvc)})
    c50 = eps_pairs[0]
    c100 = eps_pairs[1]
    ok4 = chk.check(
        "A 定理 2(3) 反例（a=1/10, b=1/50）：单点 X，Reg = 2*eps' = 1/25，联合 TV = |p_S-p_t| = 3/25（01 V1.1 用 |p_S-p_t|=a+b，与本机检联合 TV=3/25 一致）",
        (c50["Reg"]["exact"] == "1/25") and (c50["TV_joint"]["exact"] == "3/25")
        and (c50["legacy_half_abs_diff"]["exact"] == "3/50") and (c50["two_eps_prime"]["exact"] == "1/25"),
        "Reg={} TV={} |pS-pt|={} legacy_half={}".format(c50["Reg"]["exact"], c50["TV_joint"]["exact"],
                                                         c50["abs_pS_minus_pt"]["exact"], c50["legacy_half_abs_diff"]["exact"]),
    )
    # 无边际时 TV 不给正下界：(i) eps' -> 0 时 Reg = 2 eps' -> 0 而 TV = delta + eps' -> delta = 1/10 > 0；
    # (ii) 配对世界：与 (a=1/10,b=1/50) 同 TV = 3/25 时 Reg 可为 0（p_S=31/50, p_t=1/2，平局取 0）
    PXb = [F(1)]
    psb = [F(31, 50)]
    ptb = [F(1, 2)]
    regb = t2_regret_direct(PXb, psb, ptb)
    tvb = t2_tv_joint(PXb, psb, ptb)
    identb = t2_regret_identity(PXb, psb, ptb)
    ok5 = chk.check(
        "A 定理 2(3) 无正下界：(i) eps'=1/100 时 Reg=1/50 < Reg(1/50)=1/25，而 TV=11/100 >= 1/10，Reg/TV 从 1/3 降至 2/11；(ii) 同 TV=3/25 的配对世界（p_S=31/50, p_t=1/2）Reg=0 => 不存在 Reg >= c*TV 的正下界",
        (c100["Reg"]["exact"] == "1/50") and (F(c100["TV_joint"]["exact"]) >= F(1, 10))
        and (c50["Reg_over_TV"]["exact"] == "1/3") and (c100["Reg_over_TV"]["exact"] == "2/11")
        and (tvb == F(3, 25)) and (tvb == F(c50["TV_joint"]["exact"])) and (regb == 0) and (identb == 0)
        and (regb < F(c50["Reg"]["exact"])),
        "Reg(1/50)={} Reg(1/100)={} TV(1/50)={} TV(1/100)={} ratios {} {} | paired: p_S=31/50,p_t=1/2 TV={} Reg={}".format(
            c50["Reg"]["exact"], c100["Reg"]["exact"], c50["TV_joint"]["exact"], c100["TV_joint"]["exact"],
            c50["Reg_over_TV"]["exact"], c100["Reg_over_TV"]["exact"], fstr(tvb), fstr(regb)),
    )
    eps_pairs.append({"eps_prime": "matched-TV pair", "p_S": fjson(psb[0]), "p_t": fjson(ptb[0]),
                      "Reg": fjson(regb), "TV_joint": fjson(tvb)})
    out["no_margin_counterexample"] = {
        "pairs": eps_pairs, "passed_values": bool(ok4), "passed_no_positive_lower_bound": bool(ok5),
    }

    # ---- (5) (N1) 符号一致 => Reg = 0 但 TV > 0 ----
    PXn = [F(1)]
    psn = [F(3, 5)]
    ptn = [F(4, 5)]
    regn = t2_regret_direct(PXn, psn, ptn)
    tvn = t2_tv_joint(PXn, psn, ptn)
    ok6 = chk.check(
        "A 定理 2(5)(N1) 符号一致：单点 p_S=3/5, p_t=4/5（同 > 1/2）=> a_S*=a_t*=1，Reg = 0 而 TV = 1/5 > 0（T1 的机制差异不产生后悔）",
        (regn == 0) and (tvn == F(1, 5)) and (t2_actions(psn) == t2_actions(ptn)),
        "Reg={} TV={} actions={} {}".format(fstr(regn), fstr(tvn), t2_actions(psn), t2_actions(ptn)),
    )
    out["sign_agreement_N1"] = {"p_S": fjson(psn[0]), "p_t": fjson(ptn[0]), "Reg": fjson(regn),
                                "TV_joint": fjson(tvn), "passed": bool(ok6)}

    # ---- (4) 总上界：Reg <= 2 L TV，且 R_t(a_S*) - R_S(a_S*) <= TV，R_S(a_S*) <= R_S(a_t*) ----
    tv_j = t2_tv_joint(PX, p_s, p_t)
    a_s = t2_actions(p_s)
    a_t = t2_actions(p_t)
    Rt_as = t2_risk(PX, p_t, a_s)
    Rs_as = t2_risk(PX, p_s, a_s)
    Rs_at = t2_risk(PX, p_s, a_t)
    ok7 = chk.check(
        "A 定理 2(4) 总上界（4 点世界）：Reg <= 2*L*TV；R_t(a_S*)-R_S(a_S*) <= TV；R_S(a_S*) <= R_S(a_t*)（a_S* 为源最优）",
        (reg <= 2 * T2_L * tv_j) and (Rt_as - Rs_as <= tv_j) and (Rs_as <= Rs_at) and (tv_j == F(33, 80)),
        "Reg={} 2*TV={} TV={} R_t(aS)-R_S(aS)={} R_S(aS)={} R_S(at)={}".format(
            fstr(reg), fstr(2 * T2_L * tv_j), fstr(tv_j), fstr(Rt_as - Rs_as), fstr(Rs_as), fstr(Rs_at)),
    )
    out["upper_bound"] = {
        "TV_joint": fjson(tv_j), "Reg": fjson(reg), "two_L_TV": fjson(2 * T2_L * tv_j),
        "R_t_aS": fjson(Rt_as), "R_S_aS": fjson(Rs_as), "R_S_at": fjson(Rs_at),
        "R_t_aS_minus_R_S_aS": fjson(Rt_as - Rs_as), "passed": bool(ok7),
    }
    return out


# ===========================================================================
# 汇总
# ===========================================================================

def run_all():
    chk = Checks()
    res = {}
    res["zero_transfer"] = zero_transfer_section(chk)
    res["positive_transfer"] = positive_transfer_section(chk)
    res["institutional_invariance"] = institutional_section(chk)
    res["lineage_rsi"] = lineage_section(chk)
    res["theorem2_t1_failure"] = theorem2_section(chk)
    return {
        "meta": {
            "module": "src/lineage_check.py",
            "version": "V2 (revised after notes/07_review_e.md)",
            "arithmetic": "fractions.Fraction (exact)",
            "dependencies": "stdlib only",
            "deterministic": True,
            "scope": {
                "finite_instances_of_theorems": [
                    "A Theorem 1 / Corollary 1' (zero transfer)",
                    "A Theorem 2 (T1-failure negative bound)",
                    "02 Lemma 1(a)(c) / Theorem 1(1)(2)(3) (transport bounds)",
                    "02 Proposition 3(b) (certificate margin, explicit mapping)",
                    "02 Conjecture 1 (real Delta sign flip threshold lambda*=1592/425)",
                    "A Proposition 3 / 3' (institutional invariance)",
                ],
                "self_consistent_toys": [
                    "exact binomial union bound (not 02 Lemma 2 / Theorem 2; no KL saving)",
                    "transport-prior bound (02 Lemma 1(c) twice; no verbatim form in 02)",
                    "lineage acceptance-gate payoff toy (not 03 Theorem 2 (E7)/(E8), not 03 Lemma 2 soundness, not 03 Def 5 gamma_g)",
                ],
                "not_machine_checked": [
                    "02 Lemma 2 / Theorem 2 / Corollary 2.1 / Proposition 2.2 / Proposition 4 / Proposition 5",
                    "03 Theorem 1 / Proposition 1.4 / Proposition 4.2 / Proposition 3(a)(b) / Definition 5",
                ],
            },
        },
        "zero_transfer": res["zero_transfer"],
        "positive_transfer": res["positive_transfer"],
        "institutional_invariance": res["institutional_invariance"],
        "lineage_rsi": res["lineage_rsi"],
        "theorem2_t1_failure": res["theorem2_t1_failure"],
        "checks": chk.items,
        "summary": {
            "n_checks": len(chk.items),
            "n_passed": sum(1 for it in chk.items if it["passed"]),
            "all_passed": chk.all_passed(),
        },
    }


def main():
    result = run_all()
    out_path = Path(__file__).resolve().parent.parent / "results" / "lineage_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    out_path.write_text(text, encoding="utf-8")
    print("wrote {} ({} chars encoded, {} bytes on disk)".format(
        out_path, len(text.encode("utf-8")), out_path.stat().st_size))
    print("checks: {}/{} passed".format(result["summary"]["n_passed"], result["summary"]["n_checks"]))
    if not result["summary"]["all_passed"]:
        for it in result["checks"]:
            if not it["passed"]:
                print("FAILED:", it["name"], "|", it["detail"])
    return result


if __name__ == "__main__":
    main()
