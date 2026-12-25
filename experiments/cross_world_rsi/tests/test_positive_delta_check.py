# -*- coding: utf-8 -*-
r"""pytest 检查（V2 修订）：src/positive_delta_check.py —— notes/09 的模型 M(N,n,gamma,p)。

覆盖：
  1. Lemma 09-2 闭式与独立枚举（测试侧自写实现，不调用模块 analyze）在网格上逐点一致；
  2. 序列级暴力枚举（itertools.product over H^n）与计数枚举一致（含 p=0、p=1、truth!=h*）；
  3. Theorem 09-1：p>=gamma <=> t>=1（与 p_k 公式）；p>=gamma 时 delta 的符号/下界；主例 9/64；
  4. Proposition 09-2：p<1/N 的精确刻画（F1：delta<0 iff P(d=0)>0 或 P(t+1<=d<=-1)>0 或 (eq 且 E_t>0)；
     N>=3,n>=2 恒严格负；N=2 奇 n 与 n=1 的零界例）、p=1/N 零、带内 delta=Q_0、p=0 的 -P_0；
  5. Proposition 09-3(a)：无对齐平均 <= 0；等号条件（确定性最小下标接收器的平均风险 == 1-P_0，N=3,n=3,gamma=1/2 => 7/16）；
  6. Prop 09-0：minimax 穷举 min_g avg risk == 1-P_0 == 均匀 MAP 风险；
  7. F6（gamma->1 时 t in {0,-1}）；F8（Et_true / Et_correction 定义）；冻结数值（表 1/2/3/4/5.5）；
  8. results/09_positive_actual_delta.json 与模块 build_results() 输出一致（可复跑/防漂移）。

所有断言使用 Fraction 精确值；确定性；无外部依赖。
运行：  & 'C:\Users\MR\anaconda3\python.exe' -m pytest -q    （在 cross_world_rsi 目录）
"""

import itertools
import json
import sys
from fractions import Fraction
from math import factorial
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import positive_delta_check as pc  # noqa: E402

F = Fraction
RES = pc.build_results()  # 运行全部检查（确定性）并供各测试复用


# ---------------------------------------------------------------------------
# 测试侧独立工具（不调用模块的 analyze / receiver_stats / sequence_stats）
# ---------------------------------------------------------------------------
def _comps(n, k):
    if k == 1:
        yield (n,)
        return
    for c in range(n + 1):
        for rest in _comps(n - c, k - 1):
            yield (c,) + rest


def _mprob(counts, probs):
    n = sum(counts)
    num = factorial(n)
    for c in counts:
        num //= factorial(c)
    p = F(num)
    for c, q in zip(counts, probs):
        p *= q ** c
    return p


def _t_exact(r, A):
    if A == 1:
        return 0, True
    t = 0
    if A > 1:
        x = F(1)
        while x * r <= A:
            x *= r
            t += 1
        return t, x == A
    x = F(1)
    while x > A:
        x /= r
        t -= 1
    return t, x == A


def _independent_counts(n, N, gamma, p, truth=0):
    """测试侧独立实现：计数枚举 + 逐 D 后验最大者集合（随机平局），返回 (P0, PE)。"""
    gamma, p = F(gamma), F(p)
    q = (1 - gamma) / (N - 1)
    r = gamma / q
    probs = [q] * N
    probs[truth] = gamma
    pri = [(1 - p) / (N - 1)] * N
    pri[0] = p
    P0 = F(0)
    PE = F(0)
    for counts in _comps(n, N):
        pr = _mprob(counts, probs)
        mx = max(counts)
        if counts[truth] == mx:
            P0 += pr / sum(1 for c in counts if c == mx)
        w = [pri[h] * r ** counts[h] for h in range(N)]
        mw = max(w)
        if w[truth] == mw:
            PE += pr / sum(1 for x in w if x == mw)
    return P0, PE


def _independent_sequence(n, N, gamma, p, truth=0):
    """测试侧独立实现：序列级遍历 H^n。"""
    gamma, p = F(gamma), F(p)
    q = (1 - gamma) / (N - 1)
    r = gamma / q
    pri = [(1 - p) / (N - 1)] * N
    pri[0] = p
    P0 = F(0)
    PE = F(0)
    for seq in itertools.product(range(N), repeat=n):
        pr = F(1)
        for z in seq:
            pr *= gamma if z == truth else q
        counts = [seq.count(h) for h in range(N)]
        mx = max(counts)
        if counts[truth] == mx:
            P0 += pr / sum(1 for c in counts if c == mx)
        w = [pri[h] * r ** counts[h] for h in range(N)]
        mw = max(w)
        if w[truth] == mw:
            PE += pr / sum(1 for x in w if x == mw)
    return P0, PE


# ---------------------------------------------------------------------------
# 1. 模块检查摘要与闭式 vs 独立枚举
# ---------------------------------------------------------------------------
def test_checks_summary_present():
    c = RES["checks"]
    assert c["enumeration_vs_closed_form_grid_checks"] == 368
    assert c["identity_enumeration_checks"] == 460
    assert c["sign_trichotomy_checks_ok"] == 460
    assert c["sign_trichotomy_fail"] == []
    assert c["sequence_bruteforce_checks"] == 9
    assert c["threshold_equivalence_checks"] == 132
    assert c["f1_characterization_checks"] > 100
    assert RES["meta"]["deterministic"] is True


def test_closed_form_vs_independent_counts():
    # 网格（含 p=0、p=1、幂点与 t<0 区）
    grid = [
        (2, 3, F(3, 4), F(4, 5)), (2, 3, F(3, 4), F(1, 4)), (2, 2, F(3, 4), F(1, 2)),
        (3, 3, F(1, 2), F(3, 5)), (3, 3, F(1, 2), F(1, 2)), (3, 3, F(1, 2), F(1, 4)),
        (3, 2, F(1, 2), F(9, 20)), (3, 1, F(1, 2), F(1, 4)), (3, 1, F(1, 2), F(0)),
        (4, 2, F(1, 2), F(3, 4)), (4, 2, F(1, 2), F(1, 5)), (4, 3, F(3, 5), F(1, 2)),
        (2, 1, F(3, 4), F(1)), (3, 2, F(2, 3), F(1)),
    ]
    for N, n, gamma, p in grid:
        a = pc.analyze(n, N, gamma, p)
        P0i, PEi = _independent_counts(n, N, gamma, p, truth=0)
        assert a["P0"] == P0i, (N, n, gamma, p)
        assert a["PE"] == PEi, (N, n, gamma, p)
        # 闭式：P0 = P(d<=0) - Q0 ; PE = P(d<=t) - eq*Et_true
        assert a["P0"] == a["Pd_le_0"] - a["Q0"]
        if p not in (F(0), F(1)):
            r = gamma * (N - 1) / (1 - gamma)
            A = p * (N - 1) / (1 - p)
            t, eq = _t_exact(r, A)
            assert a["t"] == t and a["eq"] == eq
            assert a["PE"] == a["Pd_le_t"] - (a["Et_true"] if eq else 0)
            assert a["delta"] == (a["Pd_le_t"] - a["Pd_le_0"]) + a["Q0"] - a["Et_correction"]
            if t >= 0:
                assert a["delta"] == a["Pd_1_to_t"] + a["Q0"] - a["Et_correction"]


def test_independent_sequence_bruteforce():
    cases = [
        (2, 3, F(3, 4), F(4, 5), 0), (2, 3, F(3, 4), F(4, 5), 1),
        (3, 2, F(1, 2), F(3, 5), 0), (3, 2, F(1, 2), F(3, 5), 2),
        (3, 3, F(1, 2), F(0), 0), (3, 3, F(1, 2), F(1), 1),
        (3, 1, F(1, 2), F(1, 4), 0), (2, 4, F(2, 3), F(1, 2), 0),
    ]
    for N, n, gamma, p, truth in cases:
        P0s, PEs = _independent_sequence(n, N, gamma, p, truth=truth)
        P0c, PEc = pc.receiver_stats(n, N, gamma, p, truth=truth)
        assert P0s == P0c and PEs == PEc, (N, n, gamma, p, truth)


# ---------------------------------------------------------------------------
# 2. Theorem 09-1：阈值、符号、主例
# ---------------------------------------------------------------------------
def test_threshold_equivalence_and_pk():
    for N in (2, 3, 4, 5):
        for gamma in (F(1, 2), F(3, 5), F(3, 4), F(9, 10)):
            if not (gamma > F(1, N) and gamma < 1):
                continue
            q, r = pc.channel_params(N, gamma)
            for k in (1, 2, 3):
                pk = r ** k / (N - 1 + r ** k)
                if k == 1:
                    assert pk == gamma
                for eps in (F(-1, 1000), F(0), F(1, 1000)):
                    p = pk + eps
                    if not (0 < p < 1):
                        continue
                    a = pc.analyze(0, N, gamma, p)
                    assert (a["t"] >= k) == (p >= pk), (N, gamma, k, p)


def test_theorem_09_1_positive_regime():
    # 主例：N=2, gamma=3/4, p=4/5, n=3 -> 风险 5/32 -> 1/64, Delta=9/64
    a = pc.analyze(3, 2, F(3, 4), F(4, 5))
    assert a["t"] == 1 and a["eq"] is False
    assert a["risk0"] == F(5, 32) and a["riskE"] == F(1, 64)
    assert a["delta"] == F(9, 64) and a["Q0"] == 0 and a["Pd_1_to_t"] == F(9, 64)
    # p>=gamma 网格：delta>0（n>=1），且满足下界 delta >= P(1<=d<=t-1) + E[1{d=t}/(1+T)] + Q0
    for N, gamma, p in ((2, F(3, 4), F(4, 5)), (3, F(1, 2), F(3, 5)), (3, F(1, 2), F(1, 2)),
                        (4, F(2, 5), F(4, 5)), (3, F(2, 5), F(9, 20))):
        assert p >= gamma
        for n in range(1, 7):
            a = pc.analyze(n, N, gamma, p)
            assert a["delta"] > 0, (N, n, gamma, p)
            # E[1{d=t}/(1+T)] = P(d=t) - Et_true
            et_div = a["Pd_d_eq_t"] - a["Et_true"]
            assert a["delta"] >= a["Pd_1_to_tm1"] + et_div + a["Q0"]


def test_n2_parity_and_explicit_lower_bound():
    # N=2 奇 n: Delta = P(d=1) = C(n,(n-1)/2) gamma^{(n-1)/2} q^{(n+1)/2}; 偶 n(t=1): Delta = Q0
    gamma = F(3, 4)
    from math import comb
    for n in (1, 3, 5, 7):
        a = pc.analyze(n, 2, gamma, F(4, 5))
        expect = F(comb(n, (n - 1) // 2)) * gamma ** ((n - 1) // 2) * (1 - gamma) ** ((n + 1) // 2)
        assert a["delta"] == expect and a["delta"] > 0
    for n in (2, 4, 6, 8):
        a = pc.analyze(n, 2, gamma, F(4, 5))
        assert a["Pd_1_to_t"] == 0 and a["delta"] == a["Q0"] > 0
    # 显式下界 P(d=1) >= n!/(a!(a+1)!) gamma^a q^b（N=3,4,5）
    for N in (3, 4, 5):
        for gamma, p in ((F(1, 2), F(3, 5)), (F(2, 5), F(4, 5)), (F(3, 4), F(4, 5))):
            q = (1 - gamma) / (N - 1)
            for n in range(1, 7):
                a0 = (n - 1) // 2
                b = a0 + 1 if n % 2 == 1 else a0 + 2
                lb = F(factorial(n), factorial(a0) * factorial(a0 + 1)) * gamma ** a0 * q ** b
                a = pc.analyze(n, N, gamma, p)
                assert a["Pd_ge_1"] >= lb > 0, (N, gamma, p, n, lb)


# ---------------------------------------------------------------------------
# 3. Proposition 09-2：退化 / 负迁移带（F1 修正）
# ---------------------------------------------------------------------------
def test_f1_zero_delta_boundary_examples():
    for N, n, gamma, p in ((3, 1, F(1, 2), F(1, 4)), (2, 3, F(3, 4), F(2, 5)),
                           (2, 3, F(9, 10), F(1, 4)), (3, 1, F(3, 4), F(1, 10))):
        a = pc.analyze(n, N, gamma, p)
        assert p < F(1, N)
        assert a["t"] == -1 and a["eq"] is False
        assert a["Pd_d_eq_0"] == 0 and a["delta"] == 0, (N, n, gamma, p)
        assert a["P0"] == a["PE"]


def test_f1_strict_negative_examples_and_characterization():
    # 严格负的边界例
    exp = {
        (2, 1, F(3, 4), F(1, 4)): F(-3, 8),    # t=-1, A=1/r (eq=True)
        (2, 1, F(3, 4), F(1, 10)): F(-3, 4),   # t=-2
        (3, 2, F(1, 2), F(1, 4)): F(-1, 4),    # N>=3,n>=2
        (2, 2, F(3, 4), F(1, 4)): F(-3, 16),   # N=2 even n
        (3, 1, F(1, 2), F(1, 10)): F(-1, 2),   # n=1, t=-3
    }
    for (N, n, gamma, p), val in exp.items():
        a = pc.analyze(n, N, gamma, p)
        assert a["delta"] == val and a["delta"] < 0, (N, n, gamma, p, a["delta"])
    # 精确刻画：delta<0 iff P(d=0)>0 or P(t+1<=d<=-1)>0 or (eq and E_t>0)
    for N in (2, 3, 4):
        for gamma in (F(1, 2), F(3, 5), F(3, 4)):
            if not (gamma > F(1, N)):
                continue
            for p in (F(1, 20), F(1, 10), F(1, 4), F(1, 3) - F(1, 20)):
                if not (p < F(1, N)):
                    continue
                for n in range(0, 5 if N <= 3 else 3):
                    a = pc.analyze(n, N, gamma, p)
                    cond = (a["Pd_d_eq_0"] > 0) or (a["Pd_t1_to_m1"] > 0) or (a["eq"] and a["Et_true"] > 0)
                    assert (a["delta"] < 0) == cond, (N, gamma, p, n)
    # N>=3, n>=2: 恒严格负
    for N in (3, 4):
        for gamma in (F(1, 2), F(3, 4)):
            for p in (F(1, 20), F(1, 4), F(1, 3) - F(1, 100)):
                if p < F(1, N):
                    for n in range(2, 6):
                        assert pc.analyze(n, N, gamma, p)["delta"] < 0
    # N=2 奇 n: P(d=0)=0; t=-1 且 A!=1/r => 0, 否则 <0; N=2 偶 n: 严格负
    for gamma in (F(3, 4), F(9, 10)):
        for n_even in (2, 4, 6):
            for p in (F(1, 20), F(1, 4)):
                a = pc.analyze(n_even, 2, gamma, p)
                assert a["Pd_d_eq_0"] > 0 and a["delta"] < 0
        for n_odd in (1, 3, 5):
            for p in (F(1, 10), F(1, 4), F(2, 5)):
                if p < F(1, 2):
                    a = pc.analyze(n_odd, 2, gamma, p)
                    assert a["Pd_d_eq_0"] == 0
                    if a["t"] == -1 and not a["eq"]:
                        assert a["delta"] == 0
                    else:
                        assert a["delta"] < 0


def test_prop_09_2_band_and_p0():
    # p=1/N -> 0; 1/N<p<gamma -> delta=Q0; p=0 -> -P0
    for N, gamma in ((3, F(1, 2)), (2, F(3, 4))):
        for n in (1, 2, 3, 4, 5):
            a = pc.analyze(n, N, gamma, F(1, N))
            assert a["delta"] == 0
            band_p = (F(1, N) + gamma) / 2
            a = pc.analyze(n, N, gamma, band_p)
            assert a["t"] == 0 and a["eq"] is False
            assert a["delta"] == a["Q0"] >= 0
    a = pc.analyze(3, 3, F(1, 2), 0)
    assert a["delta"] == F(-9, 16) == -a["P0"]
    a = pc.analyze(3, 2, F(3, 4), 0)
    assert a["delta"] == F(-27, 32)
    # 证书缺口例：N=10,gamma=3/4,p=1/2, n=1 => delta=0, S=KL>0；n=2 => delta=Q0=3/16
    a1 = pc.analyze(1, 10, F(3, 4), F(1, 2))
    assert a1["t"] == 0 and a1["delta"] == 0 and a1["risk0"] == a1["riskE"] == F(1, 4)
    S = float(F(1, 2)) * __import__("math").log(10 * 0.5) + 0.5 * __import__("math").log(10 * 0.5 / 9)
    assert abs(S - 0.5108256237659907) < 1e-9 and S > 0
    a2 = pc.analyze(2, 10, F(3, 4), F(1, 2))
    assert a2["delta"] == a2["Q0"] == F(3, 16)


# ---------------------------------------------------------------------------
# 4. Proposition 09-3 / 09-0 / F5 / F6 / F8
# ---------------------------------------------------------------------------
def test_prop_09_3_average_no_alignment():
    rows = RES["average_no_alignment"]
    assert len(rows) == 9
    for r in rows:
        avg = F(r["avg_risk_piE"]["exact"])
        base = F(r["baseline_risk"]["exact"])
        assert avg >= base and r["avg_delta_nonpos"] is True
        # avg_delta is stored as transfer gain = baseline_risk - avg_risk_piE (<= 0 here)
        assert base - avg == F(r["avg_delta"]["exact"])
        assert F(r["avg_delta"]["exact"]) <= 0
        if r["rho"]["exact"] == "1/3":
            assert avg == base
    # 具体值：N=3,gamma=1/2,n=1,p=3/5 -> avg 2/3 (delta -1/6)；n=3,p=4/5 -> 121/192 (delta -37/192)
    lookup = {(r["n"], r["gamma"]["exact"], r["rho"]["exact"]): r for r in rows}
    assert F(lookup[(1, "1/2", "3/5")]["avg_risk_piE"]["exact"]) == F(2, 3)
    assert F(lookup[(1, "1/2", "3/5")]["avg_delta"]["exact"]) == F(-1, 6)
    assert F(lookup[(3, "1/2", "4/5")]["avg_risk_piE"]["exact"]) == F(121, 192)
    assert F(lookup[(3, "1/2", "4/5")]["avg_delta"]["exact"]) == F(-37, 192)
    assert F(lookup[(2, "3/4", "4/5")]["avg_risk_piE"]["exact"]) == F(29, 96)


def test_f5_equality_condition_deterministic_tie():
    # 任何在 P_mix-a.e. D 上取到后验最大者的规则都取等号：确定性最小下标规则的平均风险 == 1-P0
    for N, n, gamma, expect in ((3, 3, F(1, 2), F(7, 16)), (3, 2, F(1, 2), F(1, 2)),
                                (2, 3, F(3, 4), F(5, 32)), (3, 1, F(1, 2), F(1, 2))):
        avg, risks = pc.deterministic_tie_average_risk(n, N, gamma)
        base = pc.analyze(n, N, gamma, F(1, N))["risk0"]
        assert avg == base == expect, (N, n, gamma, avg, base)
        assert all(r >= 0 for r in risks)
    # N=3,n=3,gamma=1/2 确定性平局下平局质量 3/16>0（与对称随机基线在该处不同），但平均仍取等号
    a = pc.analyze(3, 3, F(1, 2), F(1, 3))
    assert a["Pd_d_eq_0"] == F(3, 16) and F(3, 16) > 0
    assert a["risk0"] == F(7, 16)


def test_prop_09_0_minimax_bruteforce():
    mm = RES["minimax_bruteforce"]
    assert [(m["N"], m["n"]) for m in mm] == [(3, 1), (2, 3), (3, 2)]
    assert [m["n_deterministic_receivers"] for m in mm] == [27, 256, 19683]
    for m in mm:
        assert m["eq"] is True and m["eq_min_avg_risk"] is True
        assert F(m["bayes_correct"]["exact"]) == F(m["uniform_MAP_P0"]["exact"])
        assert F(m["brute_force_min_avg_risk"]["exact"]) == F(m["minimax_value"]["exact"]) == F(m["uniform_MAP_risk"]["exact"])
    # 独立复核 (N=3,n=1,gamma=1/2): Bayes 正确 = 1/2, minimax = 1/2
    bc, mar, nr = pc.minimax_bruteforce(3, 1, F(1, 2))
    assert bc == F(1, 2) and mar == F(1, 2) and nr == 27


def test_f6_gamma_to_one():
    # p<1/N, gamma->1: t=-1, delta<0 且 ->0；p>1/N: t=0, delta -> 0
    a = pc.analyze(2, 3, F(9999, 10000), F(1, 10))
    assert a["t"] == -1 and a["eq"] is False and a["delta"] == F(-9999, 100000000)
    # p>1/N, gamma close to 1: t=0; n=1 时 delta=0 (d=0 不可能), n=2 时 delta=Q0 且很小 (>0)
    b = pc.analyze(1, 3, F(9999, 10000), F(4, 5))
    assert b["t"] == 0 and b["delta"] == 0
    b2 = pc.analyze(2, 3, F(9999, 10000), F(4, 5))
    assert b2["t"] == 0 and b2["delta"] == b2["Q0"] and 0 < b2["delta"] < F(1, 1000)


def test_et_true_and_correction_definitions():
    rows = RES["et_definition_checks"]
    want = [(2, 1, "3/4", "4/5", "1/8", "0"), (2, 3, "3/4", "4/5", "9/128", "0"),
            (3, 3, "1/2", "1/10", "1/12", "0"), (3, 3, "1/2", "1/4", "3/16", "0"),
            (3, 3, "1/2", "9/20", "1/8", "0"), (3, 3, "1/2", "3/5", "3/32", "0")]
    assert len(rows) == len(want)
    for r, (N, n, g, p, et, etc) in zip(rows, want):
        assert (r["N"], r["n"], r["gamma"]["exact"], r["rho"]["exact"]) == (N, n, g, p)
        assert r["Et_true"]["exact"] == et and r["Et_correction"]["exact"] == etc
    # eq 点时 Et_correction = Et_true (例: N=3,gamma=1/2,n=3,p=1/2 => t=1, eq=True, E_t=3/32)
    a = pc.analyze(3, 3, F(1, 2), F(1, 2))
    assert a["eq"] is True and a["Et_true"] == F(3, 32) and a["Et_correction"] == F(3, 32)
    assert a["delta"] == a["Pd_1_to_t"] + a["Q0"] - a["Et_correction"] == F(7, 32)
    # p=0,1: Et_true / Et_correction 为 None；且 delta=-P0 / 1-P0
    for p, exp in ((F(0), lambda a: -a["P0"]), (F(1), lambda a: 1 - a["P0"])):
        a = pc.analyze(3, 3, F(1, 2), p)
        assert a["Et_true"] is None and a["Et_correction"] is None
        assert a["delta"] == exp(a)


# ---------------------------------------------------------------------------
# 5. 冻结数值（与笔记 表 1/2/3/4/5.5/5.6 逐项一致）
# ---------------------------------------------------------------------------
def test_frozen_tables():
    main = RES["table_main_N2_gamma3_4_rho4_5"]
    delta_want = ["1/2", "1/4", "3/16", "9/64", "27/256", "45/512", "135/2048", "945/16384", "2835/65536"]
    assert [r["delta"]["exact"] for r in main] == delta_want
    assert main[3]["risk0"]["exact"] == "5/32" and main[3]["riskE"]["exact"] == "1/64"
    assert main[3]["Et_true"]["exact"] == "9/128" and main[3]["Et_correction"]["exact"] == "0"
    assert main[1]["Et_true"]["exact"] == "1/8"

    sweep = RES["table_degradation_N3_gamma1_2_n3"]
    rho_want = ["0", "1/10", "1/4", "1/3", "9/20", "1/2", "3/5", "2/3", "4/5", "9/10"]
    delta_want = ["-9/16", "-7/16", "-1/16", "0", "1/8", "7/32", "5/16", "23/64", "27/64", "7/16"]
    assert [r["rho"]["exact"] for r in sweep] == rho_want
    assert [r["delta"]["exact"] for r in sweep] == delta_want
    assert [r["Et_true"]["exact"] for r in sweep[1:]] == ["1/12", "3/16", "1/8", "1/8", "3/32", "3/32", "3/64", "1/64", "0"]
    assert [r["Et_correction"]["exact"] for r in sweep[1:]] == ["0", "0", "1/8", "0", "3/32", "0", "3/64", "1/64", "0"]

    gap = RES["table_certificate_gap_N10_gamma3_4"]
    assert gap["n1_rho1_2"]["delta"]["exact"] == "0" and gap["n1_rho1_2"]["risk0"]["exact"] == "1/4"
    assert abs(gap["n1_rho1_2"]["S_KL_piE_pi0_approx"] - 0.51082562) < 1e-6
    assert gap["n2_rho1_2"]["delta"]["exact"] == "3/16" and gap["n2_rho1_2"]["Q0"]["exact"] == "3/16"

    det = RES["table_deterministic_tiebreak_N3_gamma1_2_n3"]
    det_want = ["-11/16", "-9/16", "-3/16", "0", "0", "3/16", "3/16", "9/32", "5/16", "5/16"]
    assert [r["delta_det"]["exact"] for r in det] == det_want

    thr = RES["threshold_checks"]
    got = [(t["below_gamma"]["delta"]["exact"], t["at_gamma"]["delta"]["exact"], t["above_gamma"]["delta"]["exact"])
           for t in thr]
    assert got == [("0", "9/128", "9/64"), ("1/8", "7/32", "5/16"), ("0", "1/4", "1/2"),
                   ("3/16", "3/16", "3/16"), ("1/4", "7/24", "3/8")]

    band = RES["table_n_nondependence_band_N3_gamma1_2_p2_5"]
    assert [r["delta_exact"] for r in band] == ["2/3", "0", "1/4", "1/8", "3/32", "15/128", "25/256", "35/512", "175/2048"]
    nonmono = RES["table_n_nondependence_nonmono_N3_gamma2_5_p9_20"]
    assert [r["delta_exact"] for r in nonmono] == ["783/2500", "837/3125", "1701/6250", "3969/15625", "438858/1953125"]
    assert float(F(nonmono[2]["delta_exact"])) > float(F(nonmono[1]["delta_exact"]))  # n=6->7 非单调


def test_boundary_block_in_results():
    b = RES["boundary_checks_F1_F5_F6"]
    assert len(b["f1_zero_delta_examples"]) == 4
    assert len(b["f1_negative_examples"]) == 5
    assert b["f1_characterization_checks"] == 182
    assert len(b["f5_equality_rows"]) == 4 and all(r["equal"] for r in b["f5_equality_rows"])
    assert b["f6_gamma_to_1"]["t"] == -1 and b["f6_gamma_to_1"]["delta"]["exact"] == "-9999/100000000"


# ---------------------------------------------------------------------------
# 6. JSON 与模块输出一致（可复跑 / 防漂移）
# ---------------------------------------------------------------------------
def test_results_json_matches_module_output():
    path = ROOT / "results" / "09_positive_actual_delta.json"
    assert path.exists()
    with open(path, "r", encoding="utf-8") as f:
        saved = json.load(f)
    rebuilt = json.loads(json.dumps(RES, ensure_ascii=False))
    assert saved == rebuilt
    # 字段口径：主表行不得再有歧义键 "Et"；Et_true/Et_correction 均在；meta 有 et_note
    for r in saved["table_main_N2_gamma3_4_rho4_5"]:
        assert "Et" not in r and "Et_true" in r and "Et_correction" in r
    assert "et_note" in saved["meta"]
    assert saved["meta"]["module"] == "src/positive_delta_check.py"
    assert saved["meta"]["tests"] == "tests/test_positive_delta_check.py"
