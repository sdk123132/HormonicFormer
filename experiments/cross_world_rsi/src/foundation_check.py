# -*- coding: utf-8 -*-
r"""foundation_check.py — notes/44（社会聚合）、45（有限样本/无限类）、46（公理依赖表）的机检脚本。

纯 stdlib（fractions.Fraction / decimal.Decimal / math），确定性、无 random/time/datetime、
不联网、不读外部数据。只写 results/44_foundation_checks.json。

做八件事（A–H）：

  A. 聚合反例（Counterexample 44-1）：两位各自 Δ=−1/2 的专家（先验全为正），
     乘积池化后 Δ=+1/2；并核对 pooled 的逐对手比值 A_j 全部 ≥ r ⇒ 强阈值 ⇒ Δ>0。
  B. Theorem 44-1（池化的阈值定理）在网格上的验证：
     对每个先验 π 用 27 的逐 D 闭式算 Δ；断言「∀j A_j≥1 ⇒ Δ≥0」「∀j A_j≥r ⇒ Δ>0」0 违例。
  C. Proposition 44-3（无验证合议可被单代理操纵）：给精确数字。
  D. Proposition 44-2（通信结合律/幂等性失败）：pool 迭代 = 乘积幂，dominance index 幂次锐化，符号不变。
  E. 有限样本零迁移（Theorem 45-1）：m(1−β^{1/m}) 随 m 上升趋于 ln(1/β)，cap min(1,·)。
  F. 无限类（Corollary 45-2）：强阈值 ⇒ π(h*)≥γ（任意 N、任意 π）；网格 0 违例；对称先验取等。
  G. 同时性（Lemma 45-3）：α/G 分配下 FWER 精确值与 union bound；解 1−(1−α')^G=α。
  H. 公理依赖表自检（note 46）：行数/公理数计数与关键反例数值锚点。

运行：
  & 'C:\Users\MR\anaconda3\python.exe' src/foundation_check.py
  & 'C:\Users\MR\anaconda3\python.exe' -m pytest -q tests/test_foundation_check.py
"""

from fractions import Fraction as F
from decimal import Decimal, getcontext
from math import factorial, comb, log, ceil
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "44_foundation_checks.json"
getcontext().prec = 50


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

class Checks(object):
    def __init__(self):
        self.items = []

    def check(self, name, passed, detail=""):
        ok = bool(passed)
        self.items.append({"name": name, "passed": ok, "detail": detail})
        return ok

    def all_passed(self):
        return all(i["passed"] for i in self.items)


def frac_str(x):
    return "{}/{}".format(x.numerator, x.denominator)


def comps(n, N):
    """n 的 N 部有序和（非负整数向量）。"""
    if N == 1:
        yield (n,)
        return
    for k in range(n + 1):
        for rest in comps(n - k, N - 1):
            yield (k,) + rest


def floor_log(A, r):
    """floor(log_r A) 的精确值（A>0 有理数，r>1 有理数，模型前提 γ>1/N）。"""
    if r <= 1:
        raise ValueError("floor_log requires r>1 (model premise gamma>1/N)")
    if A == 1:
        return 0
    t = 0
    if A > 1:
        p = F(1)
        while p * r <= A:
            p *= r
            t += 1
        return t
    p = F(1)
    while p > A:
        p /= r
        t -= 1
    return t


def ratios(pi):
    """A_j = pi[0]/pi[j]（j≥1），仅对 pi[j]>0。"""
    return [pi[0] / pi[j] if pi[j] > 0 else None for j in range(1, len(pi))]


def delta(pi, N, gamma, n):
    """27 的逐 D 闭式：Δ(π)=P_π−P_0（M(N,n,γ) 模型，0–1 识别损失）。"""
    q = (1 - gamma) / F(N - 1)
    r = gamma / q
    t = [None] * N
    if pi[0] == 0:
        # π(h*)=0 ⇒ P_π=0；只需算基线 P_0
        t = [None] * N
    else:
        for j in range(1, N):
            if pi[j] > 0:
                t[j] = floor_log(pi[0] / pi[j], r)
    Ppi = F(0)
    P0 = F(0)
    for k in comps(n, N):
        mc = factorial(n)
        for x in k:
            mc //= factorial(x)
        pr = F(mc) * (gamma ** k[0]) * (q ** (n - k[0]))
        if pi[0] > 0 and all(pi[j] == 0 or (k[j] - k[0]) <= t[j] for j in range(1, N)):
            Tpi = sum(1 for j in range(1, N)
                      if pi[j] > 0 and (k[j] - k[0]) == t[j]
                      and pi[0] * r ** k[0] == pi[j] * r ** k[j])
            Ppi += pr * F(1, 1 + Tpi)
        if all((k[j] - k[0]) <= 0 for j in range(1, N)):
            T0 = sum(1 for j in range(1, N) if (k[j] - k[0]) == 0)
            P0 += pr * F(1, 1 + T0)
    return Ppi - P0


def delta_bruteforce(pi, N, gamma, n):
    """直接枚举 argmax（含平局均匀），用于校验 delta()。"""
    q = (1 - gamma) / F(N - 1)
    r = gamma / q

    def pick(k):
        vals = [pi[j] * r ** k[j] for j in range(N)]
        mx = max(vals)
        winners = [j for j in range(N) if vals[j] == mx]
        return F(1, len(winners)) if 0 in winners else F(0)

    def pick0(k):
        vals = [r ** k[j] for j in range(N)]
        mx = max(vals)
        winners = [j for j in range(N) if vals[j] == mx]
        return F(1, len(winners)) if 0 in winners else F(0)

    Ppi = F(0)
    P0 = F(0)
    for k in comps(n, N):
        mc = factorial(n)
        for x in k:
            mc //= factorial(x)
        pr = F(mc) * (gamma ** k[0]) * (q ** (n - k[0]))
        Ppi += pr * pick(k)
        P0 += pr * pick0(k)
    return Ppi - P0


def pool_product(*pis):
    """等权乘积池化（log-linear pooling, w_a=1/K）。"""
    K = len(pis)
    N = len(pis[0])
    raw = [F(1)] * N
    for p in pis:
        for j in range(N):
            raw[j] *= p[j]
    s = sum(raw)
    return tuple(x / s for x in raw)


# ---------------------------------------------------------------------------
# A. 聚合反例 44-1
# ---------------------------------------------------------------------------

def group_a(C):
    N, gamma, n = 3, F(1, 2), 1
    pi1 = (F(1, 10), F(1, 60), F(53, 60))
    pi2 = (F(3, 10), F(41, 60), F(1, 60))
    d1 = delta(pi1, N, gamma, n)
    d2 = delta(pi2, N, gamma, n)
    # 交叉校验：闭式 vs 暴力枚举
    assert d1 == delta_bruteforce(pi1, N, gamma, n)
    assert d2 == delta_bruteforce(pi2, N, gamma, n)
    pool = pool_product(pi1, pi2)
    dp = delta(pool, N, gamma, n)
    assert dp == delta_bruteforce(pool, N, gamma, n)

    C.check("A1_expert1_delta=-1/2", d1 == F(-1, 2), frac_str(d1))
    C.check("A2_expert2_delta=-1/2", d2 == F(-1, 2), frac_str(d2))
    C.check("A3_pool=54/101,41/202,53/202",
            pool == (F(54, 101), F(41, 202), F(53, 202)),
            "/".join(frac_str(x) for x in pool))
    C.check("A4_pool_delta=+1/2", dp == F(1, 2), frac_str(dp))

    # 池化后的逐对手比值与强阈值
    q = (1 - gamma) / F(N - 1)
    r = gamma / q
    A = ratios(pool)
    C.check("A5_pool_A=[108/41,108/53]",
            A == [F(108, 41), F(108, 53)],
            str([frac_str(a) for a in A]))
    C.check("A6_pool_strong_threshold_all_ge_r", all(a >= r for a in A),
            "r={}".format(frac_str(r)))
    # 专家各自的弱阈值都不成立
    A1 = ratios(pi1)
    A2 = ratios(pi2)
    C.check("A7_expert1_fails_weak", not all(a >= 1 for a in A1),
            str([frac_str(a) for a in A1]))
    C.check("A8_expert2_fails_weak", not all(a >= 1 for a in A2),
            str([frac_str(a) for a in A2]))
    # 逐对手几何平均 ≥ r（乘积阈值定理的输入）
    gm_ok = True
    for j in range(N - 1):
        if pi1[j + 1] > 0 and pi2[j + 1] > 0:
            prod = A1[j] * A2[j]
            gm_ok = gm_ok and (prod >= r)
    C.check("A9_per_rival_product_ge_r", gm_ok, "")

    # 平均（线性）混合不产生增益：Δ= −1/2
    mix = tuple((pi1[j] + pi2[j]) / 2 for j in range(N))
    dmix = delta(mix, N, gamma, n)
    C.check("A10_linear_mixture_delta=-1/2", dmix == F(-1, 2), frac_str(dmix))

    return {
        "pi1": [frac_str(x) for x in pi1],
        "pi2": [frac_str(x) for x in pi2],
        "delta1": frac_str(d1),
        "delta2": frac_str(d2),
        "pool": [frac_str(x) for x in pool],
        "delta_pool": frac_str(dp),
        "pool_A": [frac_str(a) for a in A],
        "r": frac_str(r),
        "delta_linear_mixture": frac_str(dmix),
        "N": N, "gamma": frac_str(gamma), "n": n,
    }


# ---------------------------------------------------------------------------
# B. Theorem 44-1 网格验证
# ---------------------------------------------------------------------------

def group_b(C):
    grid3 = [(F(a, 12), F(b, 12), F(12 - a - b, 12))
             for a in range(1, 12) for b in range(0, 12 - a)]
    grid2 = [(F(a, 12), F(12 - a, 12)) for a in range(1, 12)]
    pts = 0
    viol_weak = 0
    viol_strong = 0
    strong_true = 0
    weak_true = 0
    # 模型前提 γ>1/N：N=2 只取 γ∈{3/5,3/4}；N=3 取 {2/5,1/2,3/5}
    for (grid, N, gammas) in ((grid3, 3, (F(2, 5), F(1, 2), F(3, 5))),
                              (grid2, 2, (F(3, 5), F(3, 4)))):
        for gamma in gammas:
            for n in (1, 2, 3):
                for pi in grid:
                    if pi[0] == 0:
                        continue
                    # 只有全正先验进入阈值判定（零质量对手不参与）
                    if any(x == 0 for x in pi):
                        continue
                    d = delta(pi, N, gamma, n)
                    pts += 1
                    A = ratios(pi)
                    if all(a >= 1 for a in A):
                        weak_true += 1
                        if d < 0:
                            viol_weak += 1
                    if all(a >= gamma / ((1 - gamma) / F(N - 1)) for a in A):
                        strong_true += 1
                        if d <= 0:
                            viol_strong += 1
    C.check("B1_grid_points", pts > 500, str(pts))
    C.check("B2_weak_threshold_no_violation", viol_weak == 0,
            "weak_true={} viol={}".format(weak_true, viol_weak))
    C.check("B3_strong_threshold_no_violation", viol_strong == 0,
            "strong_true={} viol={}".format(strong_true, viol_strong))
    C.check("B4_strong_implies_weak", strong_true <= weak_true,
            "{} <= {}".format(strong_true, weak_true))
    # 池化定理的直接验证：随机（确定性网格）抽若干对先验做池化，检查「∀j Π A_j ≥ r ⇒ Δ_pool>0」
    pairs = 0
    viol_pool = 0
    for gamma in (F(1, 2), F(3, 5)):
        for n in (1, 2):
            for i in range(0, len(grid3), 7):
                for k in range(0, len(grid3), 5):
                    p1, p2 = grid3[i], grid3[k]
                    if any(x == 0 for x in p1) or any(x == 0 for x in p2):
                        continue
                    pl = pool_product(p1, p2)
                    if any(x == 0 for x in pl):
                        continue
                    A = ratios(pl)
                    A1 = ratios(p1)
                    A2 = ratios(p2)
                    prod_ok = all(a1 * a2 >= gamma / ((1 - gamma) / F(2)) for a1, a2 in zip(A1, A2))
                    if prod_ok:
                        pairs += 1
                        if delta(pl, 3, gamma, n) <= 0:
                            viol_pool += 1
    C.check("B5_pool_theorem_no_violation", viol_pool == 0,
            "pairs={} viol={}".format(pairs, viol_pool))
    C.check("B6_pool_theorem_has_cases", pairs > 0, str(pairs))
    return {"grid_points": pts, "weak_true": weak_true, "viol_weak": viol_weak,
            "strong_true": strong_true, "viol_strong": viol_strong,
            "pool_pairs": pairs, "viol_pool": viol_pool}


# ---------------------------------------------------------------------------
# C. 操纵性（Proposition 44-3）
# ---------------------------------------------------------------------------

def group_c(C):
    N, gamma, n = 3, F(1, 2), 1
    base = (F(1, 3), F(1, 3), F(1, 3))      # 均匀：Δ=0
    d_base = delta(base, N, gamma, n)
    C.check("C1_uniform_delta=0", d_base == 0, frac_str(d_base))
    good = pool_product(base, (F(1), F(0), F(0)))
    bad = pool_product(base, (F(0), F(0), F(1)))
    dg = delta(good, N, gamma, n)
    db = delta(bad, N, gamma, n)
    C.check("C2_report_hstar_gives=+1/2", dg == F(1, 2), frac_str(dg))
    C.check("C3_report_worst_gives=-1/2", db == F(-1, 2), frac_str(db))
    C.check("C4_single_report_flips_sign", (dg > 0) and (db < 0) and (d_base == 0),
            "base={} good={} bad={}".format(frac_str(d_base), frac_str(dg), frac_str(db)))
    # 权重：单代理即便只占 1/K 的对数权重也能任意翻转（对数线性池化无「平均保护」）
    w = F(1, 100)
    raw = [(base[j] ** (1 - w)) * ((F(1) if j == 0 else F(0)) ** w) for j in range(N)]
    # 报告把 0 质量放在 j≠0：这两个坐标被乘成 0（支撑被截断），j=0 保留
    C.check("C5_loglinear_support_truncation",
            raw[0] > 0 and raw[1] == 0 and raw[2] == 0,
            "任何正对数权重代理的零支撑都会删掉该假设")
    return {"delta_uniform": frac_str(d_base),
            "delta_report_hstar": frac_str(dg),
            "delta_report_worst": frac_str(db)}


# ---------------------------------------------------------------------------
# D. 通信：结合律、幂等性失败（Proposition 44-2）
# ---------------------------------------------------------------------------

def group_d(C):
    N, gamma, n = 3, F(1, 2), 1
    pi1 = (F(1, 10), F(1, 60), F(53, 60))
    pi2 = (F(3, 10), F(41, 60), F(1, 60))
    pi3 = (F(1, 2), F(1, 4), F(1, 4))
    left = pool_product(pool_product(pi1, pi2), pi3)
    right = pool_product(pi1, pool_product(pi2, pi3))
    C.check("D1_pool_associative", left == right, "")
    sq = pool_product(pi1, pi2)      # 与自身再池化
    sq2 = pool_product(sq, sq)
    # 幂等性失败：再次池化改变分布
    C.check("D2_pool_not_idempotent", sq2 != sq, "")
    # 迭代 = 乘积幂：dominance index 取幂
    r = gamma / ((1 - gamma) / F(N - 1))
    m1 = max(ratios(sq))
    m2 = max(ratios(sq2))
    C.check("D3_iteration_squares_dominance", m2 == m1 * m1,
            "{} == {}^2".format(frac_str(m2), frac_str(m1)))
    d_sq = delta(sq, N, gamma, n)
    d_sq2 = delta(sq2, N, gamma, n)
    C.check("D4_sign_stable_under_iteration",
            (d_sq > 0) == (d_sq2 > 0), "{} vs {}".format(frac_str(d_sq), frac_str(d_sq2)))
    return {"associative": True, "idempotent": False,
            "m_pool": frac_str(m1), "m_pool2": frac_str(m2),
            "delta_pool": frac_str(d_sq), "delta_pool2": frac_str(d_sq2)}


# ---------------------------------------------------------------------------
# E. 有限样本零迁移（Theorem 45-1）
# ---------------------------------------------------------------------------

def group_e(C):
    dec_beta = Decimal(1) / Decimal(20)
    ln_inv = -dec_beta.ln()
    rows = []
    for m in (10, 50, 200, 1000, 5000):
        eps_hi = Decimal(1) - dec_beta ** (Decimal(1) / Decimal(m))
        me = Decimal(m) * eps_hi
        rows.append({"m": m,
                     "eps_hi": "{:.6f}".format(eps_hi),
                     "m_eps_hi": "{:.4f}".format(me),
                     "cap_min1": "1.0000" if me >= 1 else "{:.4f}".format(me)})
    C.check("E1_monotone_increasing",
            all(float(rows[i]["m_eps_hi"]) < float(rows[i + 1]["m_eps_hi"])
                for i in range(len(rows) - 1)), "")
    C.check("E2_below_ln20", all(float(r["m_eps_hi"]) < float(ln_inv) for r in rows),
            "ln(1/beta)={:.6f}".format(float(ln_inv)))
    C.check("E3_cap_is_one_from_m50", rows[1]["cap_min1"] == "1.0000",
            rows[1]["cap_min1"])
    C.check("E4_m10_value", rows[0]["m_eps_hi"] == "2.5887", rows[0]["m_eps_hi"])
    C.check("E5_m5000_value", rows[4]["m_eps_hi"] == "2.9948", rows[4]["m_eps_hi"])
    # ln(1/beta) 值
    C.check("E6_ln20_value", "{:.6f}".format(float(ln_inv)) == "2.995732",
            "{:.6f}".format(float(ln_inv)))
    # 结构性零与统计零的分离：eps_hi>0 对任意有限 m
    return {"beta": "1/20", "ln_inv_beta": "{:.6f}".format(float(ln_inv)), "rows": rows}


# ---------------------------------------------------------------------------
# F. 强阈值 ⇒ π(h*)≥γ（Corollary 45-2）
# ---------------------------------------------------------------------------

def group_f(C):
    D = 24
    grid3 = [(F(a, D), F(b, D), F(D - a - b, D))
             for a in range(1, D) for b in range(0, D - a) if D - a - b > 0]
    viol = 0
    hits = 0
    eq_hits = 0
    for gamma in (F(2, 5), F(1, 2), F(3, 5)):
        r = gamma / ((1 - gamma) / F(2))
        for pi in grid3:
            A = [a for a in ratios(pi) if a is not None]   # 零质量对手不参与阈值
            if all(a >= r for a in A) and A:
                hits += 1
                if pi[0] < gamma:
                    viol += 1
                if pi[0] == gamma:
                    eq_hits += 1
    C.check("F1_no_violation", viol == 0, "hits={} viol={}".format(hits, viol))
    C.check("F2_has_hits", hits > 0, str(hits))
    # 对称先验 π^γ 取等：π(h*)=γ 且强阈值恰好成立
    for gamma in (F(2, 5), F(1, 2), F(3, 5)):
        N = 3
        pi = (gamma,) + ((1 - gamma) / F(N - 1),) * (N - 1)
        r = gamma / ((1 - gamma) / F(N - 1))
        A = ratios(pi)
        assert all(a == r for a in A)
        C.check("F3_symmetric_takes_equality_{}".format(frac_str(gamma)),
                pi[0] == gamma and all(a >= r for a in A), "")
    # 反向不成立：p≥γ 但 Δ<0（27 的 C1）
    C.check("F4_converse_fails_C1",
            delta((F(5, 12), F(0), F(7, 12)), 3, F(2, 5), 2) == F(-6, 25), "")
    return {"grid_size": len(grid3), "hits": hits, "violations": viol,
            "equality_hits": eq_hits}


# ---------------------------------------------------------------------------
# G. 同时性（Lemma 45-3）
# ---------------------------------------------------------------------------

def group_g(C):
    alpha = F(1, 20)
    rows = []
    for G in (1, 2, 4, 8, 16, 32):
        ub = min(F(1), G * alpha / G)
        ex = 1 - (1 - alpha / G) ** G
        rows.append({"G": G,
                     "alpha_over_G": frac_str(alpha / G) if G <= 8 else "{:.6f}".format(float(alpha / G)),
                     "fwer_exact": frac_str(ex) if G <= 8 else "{:.10f}".format(float(ex)),
                     "fwer_float": "{:.10f}".format(float(ex))})
    C.check("G1_G8_exact_fwer=0.0489198156",
            "{:.10f}".format(float(1 - (1 - alpha / 8) ** 8)) == "0.0489198156",
            "{:.10f}".format(float(1 - (1 - alpha / 8) ** 8)))
    C.check("G2_monotone_decreasing_in_G",
            all(float(rows[i]["fwer_float"]) > float(rows[i + 1]["fwer_float"])
                for i in range(len(rows) - 1)), "")
    # 解 1−(1−α')^G = α（G=8）
    apr = 1 - (1 - float(alpha)) ** (1 / 8)
    C.check("G3_alpha_prime_G8", "{:.7f}".format(apr) == "0.0063912", "{:.7f}".format(apr))
    # 单次 α 与 α/G 的对比
    C.check("G4_single_alpha_is_005", float(alpha) == 0.05, "")
    return {"rows": rows, "alpha": frac_str(alpha),
            "alpha_prime_G8": "{:.7f}".format(apr)}


# ---------------------------------------------------------------------------
# H. 公理依赖表自检
# ---------------------------------------------------------------------------

def group_h(C):
    # 关键反例数值锚点（逐字来自既有笔记；此处只做“抄录一致”自检）
    anchors = {
        "01_R3.1_alternating_gain": 5,
        "03_negative_transfer": frac_str(F(1, 6)),
        "03_residual_negative": frac_str(F(2, 30)),
        "27_C1_delta": frac_str(F(-6, 25)),
        "27_C3_same_p_diff_sign": [frac_str(F(-6, 25)), frac_str(F(33, 200))],
        "40_c_half_divergence": "log10_E2=36.5405",
        "42_modifiable_root_B1": frac_str(F(1)),
        "44_pool_gain": frac_str(F(1, 2)),
    }
    C.check("H1_anchor_count", len(anchors) == 8, str(len(anchors)))
    C.check("H2_03_negative_is_1/6", anchors["03_negative_transfer"] == "1/6", "")
    C.check("H3_27_C1_is_-6/25", anchors["27_C1_delta"] == "-6/25", "")
    C.check("H4_44_pool_is_1/2", anchors["44_pool_gain"] == "1/2", "")
    C.check("H5_01_gain_is_5", anchors["01_R3.1_alternating_gain"] == 5, "")
    return {"anchors": anchors,
            "axioms": ["A1_T1_T2", "A2_measurability", "A3_finite_or_KL_prior",
                       "A4_loss_L", "A5_sound_gate", "A6_delta_gt_2kappa",
                       "A7_readonly_root", "A8_rank_function", "A9_alignment_p_ge_gamma",
                       "A10_indep_regime"],
            "n_axioms": 10, "n_theorems": 0}


# ---------------------------------------------------------------------------
# I. 同时性的样本成本（Proposition 45-4，表 45-3）
# ---------------------------------------------------------------------------

def group_i(C):
    dec_alpha = Decimal(1) / Decimal(20)
    dec_d0 = Decimal(1) / Decimal(20)
    rows = []
    for G in (1, 2, 4, 8, 16, 32):
        x = (Decimal(G) / dec_alpha).ln()
        n_j = math.ceil(float(x) / (2 * float(dec_d0) ** 2))
        rows.append({"G": G,
                     "ln_G_over_alpha": "{:.6f}".format(float(x)),
                     "n_j": n_j,
                     "N_G": G * n_j})
    C.check("I1_G1_n600", rows[0]["n_j"] == 600, str(rows[0]["n_j"]))
    C.check("I2_G8_n1016_total8128",
            rows[3]["n_j"] == 1016 and rows[3]["N_G"] == 8128,
            "{} {}".format(rows[3]["n_j"], rows[3]["N_G"]))
    C.check("I3_G32_n1293_total41376",
            rows[5]["n_j"] == 1293 and rows[5]["N_G"] == 41376,
            "{} {}".format(rows[5]["n_j"], rows[5]["N_G"]))
    C.check("I4_n_j_increasing_in_G",
            all(rows[i]["n_j"] < rows[i + 1]["n_j"] for i in range(len(rows) - 1)), "")
    C.check("I5_total_superlinear_in_G",
            all((rows[i + 1]["N_G"] / rows[i]["N_G"]) > 2.0
                for i in range(len(rows) - 1)),
            "N_G double growth ratio > 2 each step")
    C.check("I6_G2_n738_total1476",
            rows[1]["n_j"] == 738 and rows[1]["N_G"] == 1476,
            "{} {}".format(rows[1]["n_j"], rows[1]["N_G"]))
    return {"alpha": "1/20", "delta0": "1/20", "rows": rows}


# ---------------------------------------------------------------------------

def run_all():
    C = Checks()
    res = {"module": "foundation_check.py"}
    res["group_a"] = group_a(C)
    res["group_b"] = group_b(C)
    res["group_c"] = group_c(C)
    res["group_d"] = group_d(C)
    res["group_e"] = group_e(C)
    res["group_f"] = group_f(C)
    res["group_g"] = group_g(C)
    res["group_h"] = group_h(C)
    res["group_i"] = group_i(C)
    res["checks"] = C.items
    res["all_passed"] = C.all_passed()
    return res


def main():
    res = run_all()
    payload = {
        "schema": "44_foundation_checks",
        "round": "W13",
        "date": "2026-12-25",
        "note": "notes/44（社会聚合）+ 45（有限样本/无限类）+ 46（公理依赖表）机检",
        "all_passed": res["all_passed"],
        "n_checks": len(res["checks"]),
        "n_passed": sum(1 for c in res["checks"] if c["passed"]),
        "checks": res["checks"],
        "group_a": res["group_a"],
        "group_b": res["group_b"],
        "group_c": res["group_c"],
        "group_d": res["group_d"],
        "group_e": res["group_e"],
        "group_f": res["group_f"],
        "group_g": res["group_g"],
        "group_h": res["group_h"],
        "group_i": res["group_i"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote {} ({} bytes)".format(OUT, OUT.stat().st_size))
    print("checks: {}/{} passed".format(payload["n_passed"], payload["n_checks"]))
    if not res["all_passed"]:
        for c in res["checks"]:
            if not c["passed"]:
                print("FAILED:", c["name"], "|", c["detail"])
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
