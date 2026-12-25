# -*- coding: utf-8 -*-
"""pytest 检查（V2 修订）：src/lineage_check.py 的不变量、精确数值、check 谓词灵敏度。

V2 审稿后新增：
  - 模块侧量写进断言（n0_table 的 bound = 1/2*min(m*eps,1)、gate 的 alpha/power、PB 的 eta_h、证书边际、D4 余量）；
  - 负向/灵敏度测试：饱和谓词对 sat_rho=2 注入必须为 False；zt_bound_ok / pt_eta_is_valid /
    lin_saturation_predicate 对坏输入必须为 False；pt_certificate_ok 对域外输入（eps_B<=0、eps_B>1、b0<=0、r_S<0）必须为 False；
  - A 的 Theorem 2（T1 失效负界）的精确核验；02 命题 3(b) 证书边际与 02 猜想 1 阈值的区分；
  - 新增非对称目标类稳健性、Cor 1' 两族枚举、多代零迁移。
所有断言使用 Fraction 精确值；测试本身确定性、无外部依赖。
运行：  & 'C:\\Users\\MR\\anaconda3\\python.exe' -m pytest -q   （在 cross_world_rsi 目录）
"""

import sys
from fractions import Fraction
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import lineage_check as lc  # noqa: E402

F = Fraction
RUN = lc.run_all()


# ---------------------------------------------------------------------------
# 测试侧独立小工具（不调用模块的对应实现）
# ---------------------------------------------------------------------------

def _binom_window_prob(q, n, d):
    """独立实现：P(|Rhat - q| <= d)，Rhat ~ Bin(n, q)/n。"""
    q = F(q)
    d = F(d)
    return sum(F(comb(n, j)) * q ** j * (1 - q) ** (n - j)
               for j in range(n + 1) if abs(F(j, n) - q) <= d)


def _zt_setup(eps, m=2):
    t0, t1 = lc.zt_target_worlds()
    r0 = (lc.zt_risk(t0, "h0"), lc.zt_risk(t0, "h1"))
    r1 = (lc.zt_risk(t1, "h0"), lc.zt_risk(t1, "h1"))
    p0y = {0: F(3, 4), 1: F(1, 4)}
    p1y = {0: F(1, 4), 1: F(3, 4)}
    ps0, ps1 = lc.zt_source_worlds(eps)
    l0 = lc.dist_product(ps0, m)
    l1 = lc.dist_product(ps1, m)
    return t0, t1, r0, r1, p0y, p1y, l0, l1


# ===========================================================================
# 1. 零迁移（A 的 Theorem 1 / Corollary 1'）
# ===========================================================================

def test_zt_model_target_risks_and_minimax_baselines():
    _, _, r0, r1, p0y, p1y, _, _ = _zt_setup(F(1, 4), 2)
    assert r0 == (F(1, 4), F(3, 4))
    assert r1 == (F(3, 4), F(1, 4))
    # 对称世界等式（不是 Theorem 1 的一般内容）：R_t0(h) + R_t1(h) = 1
    for h in lc.ZT_HYP:
        assert lc.zt_risk(lc.zt_target_worlds()[0], h) + lc.zt_risk(lc.zt_target_worlds()[1], h) == 1
    v, p, b0, b1, sups = lc.zt_baseline_minimax_mixed(r0, r1)
    assert (v, b0, b1) == (F(1, 2), F(1, 2), F(1, 2))
    base0, base1, g = lc.zt_baseline_n1(r0, r1, p0y, p1y)
    assert (base0, base1) == (F(3, 8), F(3, 8))
    assert g == {0: F(0), 1: F(1)}   # minimax 基线 = 跟随目标样本标签


def test_zt_eps_zero_n0_sup_gain_zero():
    _, _, r0, r1, _, _, l0, l1 = _zt_setup(F(0), 2)
    assert lc.dist_tv(*lc.zt_source_worlds(F(0))) == 0
    cells = [(l0.get(t, F(0)), l1.get(t, F(0))) for t in lc.zt_universe(2)]
    tbl = lc.receiver_gain_table(F(1, 2), F(1, 2), cells, r0, r1)
    assert max(tbl.keys()) == 0            # Theorem 1 的 sup_rho G <= 0
    assert sum(tbl.values()) == 65536
    assert tbl[F(0)] == 65536              # 本对称世界进一步全部等 0（世界对称性等式）
    gmax, gmin = lc.receiver_gain_max_closed(F(1, 2), F(1, 2), cells, r0, r1)
    assert gmax == 0 and gmin == 0


def test_zt_eps_zero_n1_sup_gain_is_exactly_zero():
    _, _, r0, r1, p0y, p1y, l0, l1 = _zt_setup(F(0), 2)
    base0, base1, _ = lc.zt_baseline_n1(r0, r1, p0y, p1y)
    cells = [(l0.get(t, F(0)) * p0y[y], l1.get(t, F(0)) * p1y[y])
             for t in lc.zt_universe(2) for y in (0, 1)]
    tbl = lc.receiver_gain_table(base0, base1, cells, r0, r1)
    assert sum(tbl.values()) == 2 ** 32
    assert max(tbl.keys()) == 0
    assert tbl[F(0)] == 2 ** 30
    assert min(tbl.keys()) == -F(1, 4)


def test_zt_bound_tightness_m2_eps_quarter():
    _, _, r0, r1, _, _, l0, l1 = _zt_setup(F(1, 4), 2)
    assert lc.dist_tv(*lc.zt_source_worlds(F(1, 4))) == F(1, 4)
    tau = lc.dist_tv(l0, l1)
    assert tau == F(7, 16)                     # = 1 - (1-eps)^m
    assert tau == 1 - (1 - F(1, 4)) ** 2
    bound = F(1, 2) * min(2 * F(1, 4), F(1))   # 1/2 * L * (m*eps ^ 1) = 1/4
    assert bound == F(1, 4)
    cells = [(l0.get(t, F(0)), l1.get(t, F(0))) for t in lc.zt_universe(2)]
    tbl = lc.receiver_gain_table(F(1, 2), F(1, 2), cells, r0, r1)
    gmax, gmin = max(tbl), min(tbl)
    assert gmax == F(7, 64) and gmin == F(-7, 64)
    assert gmax == tau / 4                     # 世界对称性等式（非 Theorem 1 内容）
    assert gmax <= bound
    assert tbl[gmax] == 1024
    assert sum(tbl.values()) == 65536
    gc, gnc = lc.receiver_gain_max_closed(F(1, 2), F(1, 2), cells, r0, r1)
    assert gc == gmax and gnc == gmin
    assert lc.zt_bound_ok(2, F(1, 4), tau, gmax) is True


def test_zt_bound_predicate_falsifiable():
    """zt_bound_ok 对坏输入必须返回 False（谓词不是恒真）。"""
    tau, gmax = F(7, 16), F(7, 64)
    assert lc.zt_bound_ok(2, F(1, 4), tau, gmax) is True
    # 1) gmax 超过上界 1/2*L*(m*eps) = 1/4
    assert lc.zt_bound_ok(2, F(1, 4), tau, F(1, 4) + F(1, 1000)) is False
    # 2) gmax 与 tau/4 不符（即使仍 <= 界）
    assert lc.zt_bound_ok(2, F(1, 4), tau, F(7, 64) + F(1, 1000)) is False
    # 3) tau 超过 m*eps ^ 1 = 1/2（gmax=tau/4=3/16 仍 <= 界 1/4，只有 tau 越界）
    assert lc.zt_bound_ok(2, F(1, 4), F(3, 4), F(3, 16)) is False
    # 4) 以压缩后的界 (L 视为 1/64) 检查 -> G_max=7/64 > 1/2*(1/64)*(1/2) = 1/256
    assert lc.zt_bound_ok(2, F(1, 4), tau, gmax, L=F(1, 64)) is False


def test_zt_bound_table_m1_m3_m4():
    _, _, r0, r1, _, _, l0, l1 = _zt_setup(F(1, 4), 1)
    assert lc.dist_tv(l0, l1) == F(1, 4)
    cells = [(l0.get(t, F(0)), l1.get(t, F(0))) for t in lc.zt_universe(1)]
    tbl = lc.receiver_gain_table(F(1, 2), F(1, 2), cells, r0, r1)
    assert max(tbl) == F(1, 16) and sum(tbl.values()) == 16
    assert max(tbl) <= F(1, 2) * F(1, 4) == F(1, 8)
    _, _, r0, r1, _, _, l0, l1 = _zt_setup(F(1, 4), 3)
    tau3 = lc.dist_tv(l0, l1)
    assert tau3 == F(37, 64)
    cells = [(l0.get(t, F(0)), l1.get(t, F(0))) for t in lc.zt_universe(3)]
    tbl = lc.receiver_gain_table(F(1, 2), F(1, 2), cells, r0, r1)
    assert sum(tbl.values()) == 2 ** 64
    assert max(tbl) == F(37, 256) == tau3 / 4
    assert max(tbl) <= F(1, 2) * min(3 * F(1, 4), F(1))
    assert tbl[max(tbl)] == 2 ** 50
    _, _, r0, r1, _, _, l0, l1 = _zt_setup(F(1, 4), 4)
    tau4 = lc.dist_tv(l0, l1)
    assert tau4 == F(175, 256)
    cells = [(l0.get(t, F(0)), l1.get(t, F(0))) for t in lc.zt_universe(4)]
    gmax, _ = lc.receiver_gain_max_closed(F(1, 2), F(1, 2), cells, r0, r1)
    assert gmax == tau4 / 4 == F(175, 1024)
    assert gmax <= F(1, 2) * min(4 * F(1, 4), F(1)) == F(1, 2)


def test_zt_tv_product_bound_all_m_eps():
    for m in (1, 2, 3, 4):
        for eps in (F(0), F(1, 4), F(1, 2), F(3, 4)):
            ps0, ps1 = lc.zt_source_worlds(eps)
            l0, l1 = lc.dist_product(ps0, m), lc.dist_product(ps1, m)
            tau = lc.dist_tv(l0, l1)
            assert tau == 1 - (1 - eps) ** m
            assert tau <= min(m * eps, F(1))
            assert tau <= m * lc.dist_tv(ps0, ps1)


def test_zt_e_forms_only_informative_part_matters():
    eps = F(1, 4)
    ps0, ps1 = lc.zt_source_worlds(eps)
    l0, l1 = lc.dist_product(ps0, 2), lc.dist_product(ps1, 2)
    forms = {
        "constant": lambda s: 0,
        "count_ones": lambda s: sum(lc.ZT_LABEL[z] for z in s),
        "any_one_label": lambda s: 1 if any(lc.ZT_LABEL[z] == 1 for z in s) else 0,
        "all_one_label": lambda s: 1 if all(lc.ZT_LABEL[z] == 1 for z in s) else 0,
        "which_one_point": lc.zt_e_prime,
        "full_sample": lambda s: s,
    }
    taus = {}
    for name, fn in forms.items():
        q0 = lc.pushforward(l0, fn)
        q1 = lc.pushforward(l1, fn)
        taus[name] = lc.dist_tv(q0, q1)
    assert taus["constant"] == 0
    assert taus["count_ones"] == 0
    assert taus["any_one_label"] == 0
    assert taus["all_one_label"] == 0
    assert taus["which_one_point"] == F(7, 16)
    assert taus["full_sample"] == F(7, 16)


def test_zt_pointwise_delta_complementarity():
    t0, t1, _, _, _, _, l0, l1 = _zt_setup(F(1, 4), 2)
    tau = lc.dist_tv(l0, l1)
    rec = {t: ("h1" if l1.get(t, F(0)) > l0.get(t, F(0)) else "h0") for t in lc.zt_universe(2)}
    rr0 = sum(l0.get(t, F(0)) * lc.zt_risk(t0, rec[t]) for t in lc.zt_universe(2))
    rr1 = sum(l1.get(t, F(0)) * lc.zt_risk(t1, rec[t]) for t in lc.zt_universe(2))
    d0, d1 = F(1, 2) - rr0, F(1, 2) - rr1
    assert (d0, d1) == (F(1, 4), F(-1, 32))
    assert d0 + d1 == 2 * (tau / 4)
    assert F(1, 2) - lc.zt_risk(t0, "h1") == F(-1, 4)
    assert F(1, 2) - lc.zt_risk(t1, "h1") == F(1, 4)
    assert F(1, 2) - lc.zt_risk(t0, "h0") == F(1, 4)
    assert F(1, 2) - lc.zt_risk(t1, "h0") == F(-1, 4)


def test_zt_n1_full_sample_gains():
    for eps, gmax_exp, bound_exp in ((F(0), F(0), F(0)), (F(1, 4), F(7, 128), F(1, 4)),
                                    (F(1, 2), F(3, 32), F(1, 2)), (F(3, 4), F(15, 128), F(1, 2))):
        _, _, r0, r1, p0y, p1y, l0, l1 = _zt_setup(eps, 2)
        base0, base1, _ = lc.zt_baseline_n1(r0, r1, p0y, p1y)
        cells = [(l0.get(t, F(0)) * p0y[y], l1.get(t, F(0)) * p1y[y])
                 for t in lc.zt_universe(2) for y in (0, 1)]
        tbl = lc.receiver_gain_table(base0, base1, cells, r0, r1)
        gmax = max(tbl)
        assert gmax == gmax_exp
        assert gmax <= bound_exp == F(1, 2) * min(2 * eps, F(1))
        assert sum(tbl.values()) == 2 ** 32
        gc, _ = lc.receiver_gain_max_closed(base0, base1, cells, r0, r1)
        assert gc == gmax


def test_zt_corollary_1prime_minimax_equality():
    # 固定源（eps=0）：承接器族与基线族各自 17 点随机化网格；两族 sup 逐点相等、inf sup = 1/2
    grid = [F(i, 16) for i in range(17)]
    r0 = (F(1, 4), F(3, 4))
    r1 = (F(3, 4), F(1, 4))
    lhs, rhs = [], []
    for p in grid:
        lhs.append(max((1 - p) * r0[0] + p * r0[1], (1 - p) * r1[0] + p * r1[1]))
        rhs.append(max((1 - p) * r0[0] + p * r0[1], (1 - p) * r1[0] + p * r1[1]))
    assert lhs == rhs
    assert min(lhs) == F(1, 2) and lhs[8] == F(1, 2)
    assert lhs[0] == F(3, 4) and lhs[-1] == F(3, 4)
    assert all(s >= F(1, 2) for s in lhs)
    out = RUN["zero_transfer"]["corollary_1prime"]
    assert out["families_equal_on_grid"] is True
    assert out["grid_points"] == 17
    assert F(out["minimax_inf_sup_mixed"]["exact"]) == F(1, 2)
    assert F(out["baseline_minimax_inf_sup_mixed"]["exact"]) == F(1, 2)
    assert F(out["deterministic_sup"]["exact"]) == F(3, 4)


def test_zt_asymmetric_target_class_robustness():
    ta0, ta1 = lc.zt_target_worlds_asym()
    ra = (lc.zt_risk(ta0, "h0"), lc.zt_risk(ta0, "h1"))
    rb = (lc.zt_risk(ta1, "h0"), lc.zt_risk(ta1, "h1"))
    assert ra == (F(1, 4), F(3, 4)) and rb == (F(9, 10), F(1, 10))
    assert ra[0] + rb[0] != 1 and ra[1] + rb[1] != 1   # 非对称：R_t0+R_t1 != 1
    v, p, b0, b1, sups = lc.zt_baseline_minimax_mixed(ra, rb)
    assert (v, p, b0, b1) == (F(17, 40), F(1), F(3, 4), F(1, 10))
    gmax_by_eps = {}
    for eps in (F(0), F(1, 4), F(1, 2)):
        ps0, ps1 = lc.zt_source_worlds(eps)
        l0, l1 = lc.dist_product(ps0, 2), lc.dist_product(ps1, 2)
        cells = [(l0.get(t, F(0)), l1.get(t, F(0))) for t in lc.zt_universe(2)]
        gmax, gmin = lc.receiver_gain_max_closed(b0, b1, cells, ra, rb)
        bound = F(1, 2) * min(2 * eps, F(1))
        assert gmax <= bound                           # 只检 Theorem 1 的上界
        if eps == 0:
            assert gmax == 0                           # eps=0 时 sup_rho G = 0
        gmax_by_eps[eps] = gmax
    assert gmax_by_eps == {F(0): F(0), F(1, 4): F(7, 64), F(1, 2): F(3, 16)}
    out = RUN["zero_transfer"]["asymmetric_target_class"]
    assert out["passed"] is True
    assert F(out["V_mm"]["exact"]) == F(17, 40)
    assert [F(r["g_max"]["exact"]) for r in out["rows"]] == [F(0), F(7, 64), F(3, 16)]
    assert [F(r["g_min"]["exact"]) for r in out["rows"]] == [F(-3, 20), F(-83, 320), F(-27, 80)]


# ===========================================================================
# 2. 正迁移：02 引理 1 / 定理 1 实例 + 自洽精确并界 + 02 命 3(b) 证书边际
# ===========================================================================

def test_pt_source_prior_and_empirical_consistency():
    Q, kS = lc.pt_source_prior()
    assert kS == {"h1": 7, "h2": 5, "h3": 9, "h4": 7, "h5": 13}
    assert sum(kS.values()) == 41
    assert Q == {"h1": F(64, 401), "h2": F(256, 401), "h3": F(16, 401),
                 "h4": F(64, 401), "h5": F(1, 401)}
    assert sum(Q.values()) == 1
    rmap_s = lc.pt_risk_map(lc.pt_source_dist())
    assert rmap_s == {"h1": F(7, 20), "h2": F(1, 4), "h3": F(9, 20), "h4": F(7, 20), "h5": F(13, 20)}
    for h in lc.PT_HYP:
        assert F(kS[h], lc.PT_M_SRC) == rmap_s[h]


def test_pt_transport_density_ratio_bound():
    src = lc.pt_source_dist()
    tgt = lc.pt_target_dist(F(1, 2))
    assert tgt == {1: F(1, 10), 2: F(7, 20), 3: F(1, 4), 4: F(3, 10)}
    C = lc.pt_density_ratio(tgt)
    assert C == F(5, 4)
    assert max(tgt[x] / src[x] for x in lc.PT_X) == C
    rmap_s, rmap_t = lc.pt_risk_map(src), lc.pt_risk_map(tgt)
    assert rmap_t == {"h1": F(3, 8), "h2": F(11, 40), "h3": F(9, 20), "h4": F(13, 40), "h5": F(5, 8)}
    for h in lc.PT_HYP:
        assert rmap_t[h] <= C * rmap_s[h]
    ratios = {h: rmap_t[h] / rmap_s[h] for h in lc.PT_HYP}
    assert max(ratios.values()) == F(11, 10)
    assert ratios["h2"] == F(11, 10) and ratios["h1"] == F(15, 14) and ratios["h4"] == F(13, 14)
    pairs = lc.pt_full_class_risk_pairs(tgt)
    assert len(pairs) == 16
    assert all(rt <= C * rs for (_, _, rs, rt) in pairs)
    assert max(rt / rs for (_, _, rs, rt) in pairs) == F(11, 10)


def test_pt_tv_overlap_bound():
    src, tgt = lc.pt_source_dist(), lc.pt_target_dist(F(1, 2))
    tv = lc.dist_tv(src, tgt)
    assert tv == F(1, 20)
    assert 1 - tv == F(19, 20)
    rmap_s, rmap_t = lc.pt_risk_map(src), lc.pt_risk_map(tgt)
    diffs = {h: abs(rmap_t[h] - rmap_s[h]) for h in lc.PT_HYP}
    assert max(diffs.values()) == F(1, 40)
    assert all(diffs[h] <= tv for h in lc.PT_HYP)
    pairs = lc.pt_full_class_risk_pairs(tgt)
    assert max(abs(rt - rs) for (_, _, rs, rt) in pairs) == F(1, 40) <= tv


def test_pt_delta_n0_exact_by_hand():
    d, eu, eq, rmap = lc.pt_delta_gibbs(0, F(1, 2))
    assert eu == F(41, 100)
    assert eq == F(4921, 16040)
    assert d == eu - eq == F(8277, 80200)
    assert d > 0


def test_pt_delta_n1_independent_hand_formula():
    dist = lc.pt_target_dist(F(1, 2))
    rmap = lc.pt_risk_map(dist)
    Q, _ = lc.pt_source_prior()
    pts = lc.pt_sample_points(dist)
    assert [(p, str(pr)) for p, pr in pts] == [((1, 0), "1/10"), ((2, 0), "7/80"), ((2, 1), "21/80"),
                                               ((3, 0), "3/16"), ((3, 1), "1/16"), ((4, 1), "3/10")]
    eu = F(0)
    eq = F(0)
    for (x, y), pz in pts:
        w = {h: F(1, 2 ** (0 if lc.pt_pred(h, x) == y else 1)) for h in lc.PT_HYP}
        Zu = sum(w.values())
        eu += pz * sum(w[h] / Zu * rmap[h] for h in lc.PT_HYP)
        wq = {h: Q[h] * w[h] for h in lc.PT_HYP}
        Zq = sum(wq.values())
        eq += pz * sum(wq[h] / Zq * rmap[h] for h in lc.PT_HYP)
    d, eu_m, eq_m, _ = lc.pt_delta_gibbs(1, F(1, 2))
    assert (eu, eq) == (eu_m, eq_m)
    assert d == F(7969519854270133, 83620122526440192)
    assert d > 0


def test_pt_delta_n2_n3_n4_positive():
    prev = F(8277, 80200)
    for n in (1, 2, 3, 4):
        d, eu, eq, _ = lc.pt_delta_gibbs(n, F(1, 2))
        assert d > 0
        assert eu > eq
        assert d < prev        # 目标数据越多，先验优势越小
        prev = d


def test_pt_erm_rule_prior_breaks_ties():
    dist = lc.pt_target_dist(F(1, 2))
    Q, _ = lc.pt_source_prior()
    e0 = lc.pt_erm_rule_expected(dist, 1, None)
    e1 = lc.pt_erm_rule_expected(dist, 1, Q)
    assert e0 == F(1159, 3200)
    assert e1 == F(231, 800)
    assert e0 - e1 == F(47, 640)
    assert lc.pt_erm_rule_expected(dist, 2, None) == F(18291, 51200)
    assert lc.pt_erm_rule_expected(dist, 2, Q) == F(37337, 128000)
    assert F(18291, 51200) - F(37337, 128000) == F(16781, 256000)


def test_pt_pb_count_states_match_sequence_enumeration():
    """计数向量聚合（多项）与显式序列枚举给出完全相同的 Gibbs 期望；状态概率和为 1。"""
    dist = lc.pt_target_dist(F(1, 2))
    pts = lc.pt_sample_points(dist)
    k = len(pts)
    rmap = lc.pt_risk_map(dist)
    loss_vec = {h: tuple(lc.pt_loss(h, x, y) for (x, y), _ in pts) for h in lc.PT_HYP}
    for n in (1, 2, 3, 4, 8):
        states = lc.pt_count_states(pts, n)
        assert len(states) == comb(n + k - 1, k - 1)
        assert sum(pr for _, pr in states) == 1
        for prior in (lc.pt_uniform_prior(), lc.pt_source_prior()[0]):
            e_states = F(0)
            for counts, pr in states:
                errs = {h: sum(counts[i] * loss_vec[h][i] for i in range(k)) for h in lc.PT_HYP}
                w = {h: prior[h] * F(1, 2 ** errs[h]) for h in lc.PT_HYP}
                Z = sum(w.values())
                e_states += pr * sum(w[h] / Z * rmap[h] for h in lc.PT_HYP)
            if n <= 4:
                assert e_states == lc.pt_expected_gibbs(dist, prior, n)


def test_pt_pb_eta_minimality_predicate_and_values():
    rmap = lc.pt_risk_map(lc.pt_target_dist(F(1, 2)))
    expected = {
        1: {"h1": "1", "h2": "1", "h3": "1", "h4": "1", "h5": "1"},
        2: {"h1": "1", "h2": "1", "h3": "1", "h4": "1", "h5": "1"},
        3: {"h1": "2/3", "h2": "1", "h3": "2/3", "h4": "1", "h5": "2/3"},
        4: {"h1": "1/2", "h2": "1/2", "h3": "3/4", "h4": "1/2", "h5": "1/2"},
        8: {"h1": "3/8", "h2": "3/8", "h3": "1/2", "h4": "3/8", "h5": "3/8"},
        16: {"h1": "1/4", "h2": "5/16", "h3": "5/16", "h4": "5/16", "h5": "1/4"},
    }
    for n, row in expected.items():
        for h in lc.PT_HYP:
            q = rmap[h]
            want = F(row[h])
            d, p_at, p_prev = lc.pt_eta_for_h(q, n, F(1, 50))
            assert d == want
            assert p_at == _binom_window_prob(q, n, d) >= 1 - F(1, 50)
            assert lc.pt_eta_is_valid(q, n, F(1, 50), d) is True
            # 独立性/最小性可证伪：d - 1/n 的概率不足；d + 1/n 非最小（若仍在 [0,1]）
            if d > 0:
                assert _binom_window_prob(q, n, d - F(1, n)) < 1 - F(1, 50)
                assert lc.pt_eta_is_valid(q, n, F(1, 50), d - F(1, n)) is False
            if d + F(1, n) <= 1:
                assert lc.pt_eta_is_valid(q, n, F(1, 50), d + F(1, n)) is False
    # 非网格值和越界值必须为 False
    assert lc.pt_eta_is_valid(F(3, 8), 4, F(1, 50), F(1, 3)) is False
    assert lc.pt_eta_is_valid(F(3, 8), 4, F(1, 50), F(3, 2)) is False
    assert lc.pt_eta_is_valid(F(3, 8), 4, F(1, 50), F(-1, 4)) is False


def test_pt_pac_bayes_bound_ge_actual():
    dist = lc.pt_target_dist(F(1, 2))
    Q, _ = lc.pt_source_prior()
    priors = {"uniform": lc.pt_uniform_prior(), "Q": Q}
    for n in (1, 4, 8, 16):
        pb = lc.pt_pb_details(dist, n, F(1, 50), priors)
        assert pb["prob_good"] >= F(9, 10)
        assert all(pb["eta_minimal"].values())
        assert all(pb["eta"] == pt for pt in [pb["eta"]])
        for name in priors:
            st = pb["stats"][name]
            assert st["max_excess_on_good"] <= 0
            assert st["max_excess_tight_all"] <= 0
            assert st["actual_mean"] > 0
        assert pb["adv_excess_max"] <= 0 and pb["adv_tight_attained"]
        if n <= 4:
            assert pb["prob_good"] == 1                      # 小 n 时界平凡（eta_max >= 3/4）
            assert pb["eta_max"] >= F(3, 4)
        if n == 16:
            assert pb["eta_max"] == F(5, 16)
            assert pb["eta_max_lt_half"] and pb["eta_max_lt_max_risk"]
            assert pb["prob_good"] < 1
            assert pb["n_states"] == comb(16 + 5, 5)
    # n=16 的非平凡性：eta_max < 1/2 且 < max_h R_t = 5/8
    pb16 = lc.pt_pb_details(dist, 16, F(1, 50), priors)
    assert pb16["eta_max"] < F(1, 2) < max(lc.pt_risk_map(dist).values())
    assert F(311, 210320) == -pb16["stats"]["uniform"]["max_excess_tight_all"]


def test_pt_transport_prior_bound_ge_actual():
    dist = lc.pt_target_dist(F(1, 2))
    Q, _ = lc.pt_source_prior()
    C = lc.pt_density_ratio(dist)
    for n in (1, 2):
        tp = lc.pt_transport_prior_check(dist, C, Q, n)
        assert tp["max_excess"] <= 0
        assert tp["max_excess_transport_only"] <= 0
        assert tp["R_S_Gibbs_Q"] == F(2333, 8020)
        assert tp["bound_min"] < tp["bound_max"]
    rmap_s = lc.pt_risk_map(lc.pt_source_dist())
    assert sum(Q[h] * rmap_s[h] for h in lc.PT_HYP) == F(2333, 8020)


def test_pt_degenerate_threshold_family_n0():
    lam_star = F(1592, 425)
    f = lambda lam: (F(4776) - F(1275) * lam) / F(40100)
    for lam in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1), F(2), F(3), F(4)):
        assert lc.pt_delta_gibbs(0, lam)[0] == f(lam)
    assert f(lam_star) == 0
    assert lc.pt_delta_gibbs(0, lam_star)[0] == 0
    assert f(F(0)) == F(1194, 10025) > 0
    assert f(F(4)) == F(-81, 10025) < 0
    assert lc.pt_delta_gibbs(0, F(4))[0] == F(-81, 10025)
    assert lc.pt_density_ratio(lc.pt_target_dist(lam_star)) == F(1221, 425)
    assert f(lam_star - F(1, 1000)) > 0
    assert f(lam_star + F(1, 1000)) < 0
    for lam in (F(0), F(1, 2), F(1), F(4)):
        assert lc.pt_density_ratio(lc.pt_target_dist(lam)) == 1 + lam / 2


def test_pt_degenerate_threshold_family_n1_n2():
    d0_4 = lc.pt_delta_gibbs(0, F(4))[0]
    d1_4 = lc.pt_delta_gibbs(1, F(4))[0]
    d2_4 = lc.pt_delta_gibbs(2, F(4))[0]
    assert d0_4 < 0 and d1_4 < 0 and d2_4 < 0
    assert d0_4 < d1_4 < d2_4
    lo1, hi1 = F(253729587, 67108864), F(63432397, 16777216)
    assert lc.pt_delta_gibbs(1, lo1)[0] > 0 and lc.pt_delta_gibbs(1, hi1)[0] < 0
    lo2, hi2 = F(256895291, 67108864), F(64223823, 16777216)
    assert lc.pt_delta_gibbs(2, lo2)[0] > 0 and lc.pt_delta_gibbs(2, hi2)[0] < 0
    assert lo1 < hi1 < lo2 < hi2


def test_pt_certificate_margin_02prop3b():
    """02 命题 3(b) 的证书边际（显式映射）：与 02 猜想 1 的真实 Delta 阈值区分。"""
    r_s = F(2333, 8020)
    b0 = F(41, 100)
    eps_star = r_s / b0
    assert eps_star == F(11665, 16441)
    c_half = lc.pt_certificate_margin(F(1, 2))
    assert (c_half["b0"], c_half["r_s"], c_half["eps_B"], c_half["eps_star"]) == (b0, r_s, F(4, 5), eps_star)
    assert c_half["M_B"] == F(7439, 160400) > 0
    c_one = lc.pt_certificate_margin(F(1))
    assert c_one["M_B"] == F(-2113, 80200) < 0
    # M_B > 0 <=> eps_B > eps_B* 在 12 点网格上逐个成立；等价于 lam < lam_cert
    lam_cert = F(2) / eps_star - 2
    assert lam_cert == F(9552, 11665)
    for lam in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1), F(5, 4), F(3, 2), F(2), F(5, 2), F(3), F(7, 2), F(4)):
        c = lc.pt_certificate_margin(lam)
        assert (c["M_B"] > 0) == (c["eps_B"] > eps_star) == (lam < lam_cert)
        assert lc.pt_certificate_ok(c["b0"], c["r_s"], c["eps_B"]) is True
        assert c["eps_B"] == F(2, 2 + lam)
    c_cert = lc.pt_certificate_margin(lam_cert)
    assert c_cert["M_B"] == 0 and c_cert["eps_B"] == eps_star
    # lam_cert 与 02 猜想 1 的 lam* 不是同一个量；区间 (lam_cert, lam*) 上证书保守：M_B<0 而 Delta>0
    lam_star = F(1592, 425)
    assert lam_cert != lam_star and lam_star - lam_cert > 2
    for lam in (F(1), F(3, 2), F(2)):
        assert lam_cert < lam < lam_star
        assert lc.pt_certificate_margin(lam)["M_B"] < 0
        assert lc.pt_delta_gibbs(0, lam)[0] > 0
    # 谓词可证伪性：证书阈值本身无效时（M_B=0）为 False；负 b0 时等价仍成立但 M_B<0
    assert (c_cert["M_B"] > 0) is False
    c_bad = lc.pt_certificate_margin(F(1, 2), b0=F(1, 10), r_s=r_s)
    assert c_bad["M_B"] < 0 and lc.pt_certificate_ok(F(1, 10), r_s, F(4, 5)) is True
    # 负向断言（R2）：域外坏输入必须使 pt_certificate_ok 为 False（否则"恒真"变异 MUT4 存活）
    assert lc.pt_certificate_ok(b0, r_s, F(0)) is False             # eps_B = 0（域外）
    assert lc.pt_certificate_ok(b0, r_s, F(-4, 5)) is False         # eps_B < 0
    assert lc.pt_certificate_ok(b0, r_s, F(3, 2)) is False          # eps_B > 1
    assert lc.pt_certificate_ok(F(0), r_s, F(4, 5)) is False        # b0 = 0
    assert lc.pt_certificate_ok(F(-1, 10), r_s, F(4, 5)) is False   # b0 < 0
    assert lc.pt_certificate_ok(b0, F(-1, 100), F(4, 5)) is False   # r_S < 0


# ===========================================================================
# 3. 制度不变推论（A 的 Proposition 3 / 3'）
# ===========================================================================

def test_ii_coincident_no_adaptive_gain():
    best, val, avg = lc.ii_const_best(lc.II_COINC)
    assert best == ["lr2"] and val == 3
    assert avg == {"lr1": F(7), "lr2": F(3), "lr3": F(8)}
    for q in (F(1, 2), F(3, 4), F(1)):
        losses = [lc.ii_rule_loss(lc.II_COINC, phi, q) for phi in lc.ii_rule_space()]
        assert min(losses) == 3
        assert val - min(losses) == 0
        mn_r, argmin = lc.ii_argmin_rules(lc.II_COINC, q)
        assert mn_r == val and argmin == [("lr2", "lr2")]   # 唯一 argmin 规则 phi ≡ lr2
    assert max(lc.ii_rule_loss(lc.II_COINC, phi, F(1, 2)) for phi in lc.ii_rule_space()) == 8
    assert max(lc.ii_rule_loss(lc.II_COINC, phi, F(1)) for phi in lc.ii_rule_space()) == F(17, 2)


def test_ii_separated_gain_formula_and_threshold():
    best, val, avg = lc.ii_const_best(lc.II_SEP)
    assert best == ["lr2"] and val == 5
    assert avg == {"lr1": F(15, 2), "lr3": F(13, 2), "lr2": F(5)}
    oracle = (F(2) + F(3)) / 2
    assert oracle == F(5, 2)
    assert val - oracle == F(5, 2)
    for q in (F(1, 2), F(5, 13), F(3, 5), F(8, 13), F(3, 4), F(1)):
        mn, best_rule = lc.ii_best_rule(lc.II_SEP, q)
        gain = val - mn
        formula = max(F(0), (13 * q - 8) / 2)
        assert gain == formula
        all_gains = [val - lc.ii_rule_loss(lc.II_SEP, phi, q) for phi in lc.ii_rule_space()]
        assert max(all_gains) == gain
    assert (13 * F(8, 13) - 8) / 2 == 0
    assert (13 * F(3, 4) - 8) / 2 == F(7, 8)
    assert (13 * F(1) - 8) / 2 == F(5, 2)
    mn1, _ = lc.ii_best_rule(lc.II_SEP, F(1))
    assert mn1 == oracle
    mn, best_rule = lc.ii_best_rule(lc.II_SEP, F(3, 4))
    assert best_rule == [{"A": "lr2", "B": "lr3"}]
    assert mn == F(33, 8)


def test_ii_T2_policy_enumeration():
    bv, vals = lc.ii_policy_enum_T2(lc.II_SEP, F(3, 4))
    assert len(vals) == 729
    assert bv == F(33, 4)
    assert 10 - bv == F(7, 4) == 2 * F(7, 8)
    bv_c, vals_c = lc.ii_policy_enum_T2(lc.II_COINC, F(3, 4))
    assert len(vals_c) == 729
    assert bv_c == 6
    assert 6 - bv_c == 0
    bv1, _ = lc.ii_policy_enum_T2(lc.II_SEP, F(1))
    assert 10 - bv1 == 5


def test_ii_delayed_signal_gives_zero_gain():
    for q in (F(3, 4), F(1)):
        bv, vals = lc.ii_policy_enum_T2(lc.II_SEP, q, delay=True)
        assert len(vals) == 27
        assert bv == 10
        assert 10 - bv == 0


def test_ii_quadratic_loss_formula():
    for q in (F(1, 2), F(3, 4), F(1)):
        r = lc.ii_quadratic(q)
        assert r["theta_star"] == F(3, 2)
        assert r["const_opt_loss"] == F(1, 4)
        assert r["const_best_on_grid"] == F(1, 4)
        assert r["gain"] == r["formula_gain"] == (q - F(1, 2)) ** 2
        assert r["adaptive_loss"] == F(1, 4) - r["gain"]
    assert lc.ii_quadratic(F(1, 2))["adaptive_loss"] == F(1, 4)
    assert lc.ii_quadratic(F(3, 4))["adaptive_loss"] == F(3, 16)
    assert lc.ii_quadratic(F(1))["adaptive_loss"] == 0
    assert lc.ii_quadratic(F(3, 4))["theta_signal_A"] == F(5, 4)
    assert lc.ii_quadratic(F(3, 4))["theta_signal_B"] == F(7, 4)
    r_eq = lc.ii_quadratic(F(3, 4), F(3, 2), F(3, 2))
    assert r_eq["gain"] == 0 and r_eq["formula_gain"] == 0
    assert r_eq["adaptive_loss"] == r_eq["const_opt_loss"] == 0


# ===========================================================================
# 4. 谱系"接受闸门收益玩具"（自洽；口径 gamma_g = sum_{j<=g} v_j A_j）
# ===========================================================================

def test_lin_gate_parameters():
    pa_t, dt = lc.lin_accept_prob(F(3, 4))
    pa_n, dn = lc.lin_accept_prob(F(1, 4))
    assert pa_t == F(189, 256)
    assert pa_n == F(13, 256)
    assert 1 - pa_t == F(67, 256)
    assert sum(dt.values()) == 1 and sum(dn.values()) == 1
    assert dt[4] == F(81, 256) and dt[3] == F(27, 64)
    assert dn[4] == F(1, 256) and dn[3] == F(3, 64)
    assert dt[3] + dt[4] == F(189, 256)
    assert dn[3] + dn[4] == F(13, 256)


def test_lin_gate_all_true_gamma_means_and_identity():
    r = lc.lin_gate_expectation(("T", "T", "T"))
    assert r["weights"] == [3, 2, 1]
    assert r["raw_v"] == [1, 1, 1]
    assert r["values"] == [3, 2, 1]            # 累计权重 w_j * v_j
    assert r["accept_probs"] == [F(189, 256)] * 3
    assert r["gamma_means"] == [F(189, 256), F(378, 256), F(567, 256)]
    assert sum(r["gamma_means"]) == r["expectation"] == r["expectation_direct"] == F(567, 128)
    assert sum(r["gamma_means"]) == F(189, 256) + F(189, 128) + F(567, 256)
    assert r["no_gate_gamma"] == 6
    assert sum(r["dist"].values()) == 1
    assert max(r["dist"]) == 6
    assert r["dist"][F(6)] == F(189, 256) ** 3
    assert r["prob_positive"] == F(16476453, 16777216)
    # 逐接受模式：Gamma = sum_g gamma_g = sum_j w_j v_j A_j（恒等）
    for mask in range(8):
        acc = [(mask >> (2 - i)) & 1 for i in range(3)]
        gam = F(3) * acc[0] + F(2) * acc[1] + F(1) * acc[2]
        g_single = F(1) * acc[0]
        g_double = F(1) * acc[0] + F(1) * acc[1]
        g_triple = F(1) * acc[0] + F(1) * acc[1] + F(1) * acc[2]
        assert g_single + g_double + g_triple == gam


def test_lin_pattern_gamma_identity():
    r = lc.lin_gate_expectation(("T", "T", "T"))
    for mask in range(8):
        gammas, total, weighted = lc.lin_pattern_gamma(mask, r["raw_v"], lc.LIN_G)
        assert len(gammas) == 3
        assert sum(gammas) == total == weighted
    gammas, total, weighted = lc.lin_pattern_gamma(0b111, r["raw_v"], lc.LIN_G)
    assert gammas == [1, 2, 3] and total == 6 and weighted == 6
    # 带噪声：P1 真, P2 噪声, P3 真；全接受模式
    rt = lc.lin_gate_expectation(("T", "N", "T"))
    gammas, total, weighted = lc.lin_pattern_gamma(0b111, rt["raw_v"], lc.LIN_G)
    assert rt["raw_v"] == [1, -3, 1]
    assert gammas == [1, -2, -1] and total == -2 == weighted
    gammas, total, weighted = lc.lin_pattern_gamma(0b101, rt["raw_v"], lc.LIN_G)  # 只接受 P1,P3
    assert gammas == [1, 1, 2] and total == 4 and weighted == 4


def test_lin_gate_mixed_and_noise():
    r = lc.lin_gate_expectation(("T", "N", "T"))
    assert r["raw_v"] == [1, -3, 1]
    assert r["values"] == [3, -6, 1]
    assert r["accept_probs"] == [F(189, 256), F(13, 256), F(189, 256)]
    assert r["gamma_means"] == [F(189, 256), F(75, 128), F(339, 256)]
    assert sum(r["gamma_means"]) == r["expectation"] == r["expectation_direct"] == F(339, 128)
    assert r["expectation"] == F(3) * F(189, 256) + F(2) * F(-3) * F(13, 256) + F(1) * F(189, 256)
    assert r["expectation"] > 0 and r["no_gate_gamma"] == -2
    r2 = lc.lin_gate_expectation(("N", "N", "N"))
    assert r2["expectation"] == r2["expectation_direct"] == F(-117, 128)
    assert r2["expectation"] == F(-18) * F(13, 256)
    assert r2["no_gate_gamma"] == -18
    for mask in range(8):
        types = tuple("T" if (mask >> i) & 1 else "N" for i in range(3))
        rr = lc.lin_gate_expectation(types)
        assert rr["expectation"] == rr["expectation_direct"]
        assert rr["expectation"] == sum(rr["gamma_means"])
        assert sum(rr["dist"].values()) == 1


def test_lin_no_gate_scenarios():
    for types, exp_gamma in ((("T", "T", "T"), F(6)), (("T", "N", "T"), F(-2)), (("N", "N", "N"), F(-18))):
        r = lc.lin_gate_expectation(types)
        assert r["no_gate_gamma"] == exp_gamma == sum(r["values"])
    assert lc.lin_gate_expectation(("T", "N", "T"))["no_gate_gamma"] == F(1) * 3 + F(-3) * 2 + F(1) * 1


def test_lin_saturation_predicate_and_values():
    sat = lc.lin_saturation(F(1, 2), 8, False, False)
    seq = [r["gamma_g"] for r in sat["rows"]]
    cum = [r["cum_gamma"] for r in sat["rows"]]
    # gamma_g = sum_{j<=g} rho^{j-1} = (1 - rho^g)/(1-rho)；统一口径（V2）
    assert seq == [F(1), F(3, 2), F(7, 4), F(15, 8), F(31, 16), F(63, 32), F(127, 64), F(255, 128)]
    assert cum == [F(1), F(5, 2), F(17, 4), F(49, 8), F(129, 16), F(321, 32), F(769, 64), F(1793, 128)]
    assert sat["limit_gamma"] == F(2)
    assert lc.lin_saturation_predicate(seq, F(1, 2), 8) is True
    gap = F(2) - seq[-1]
    assert gap == F(1, 128) == F(1, 2) ** 8 / (1 - F(1, 2))
    # 可证伪性：rho=2（无有限极限）、截断序列、改末项 -> False
    assert lc.lin_saturation_predicate(seq, F(2), 8) is False
    assert lc.lin_saturation_predicate(seq[:-1], F(1, 2), 8) is False
    bad = list(seq)
    bad[-1] = seq[-1] + F(1, 128)
    assert lc.lin_saturation_predicate(bad, F(1, 2), 8) is False
    assert lc.lin_saturation_predicate(seq, F(0), 8) is False


def test_lin_noise_collapse():
    ne = lc.lin_saturation(F(1, 2), 6, True, False)
    assert [r["gamma_g"] for r in ne["rows"]] == [F(1), F(-2), F(-7, 4), F(-19, 4), F(-75, 16), F(-123, 16)]
    assert [r["cum_gamma"] for r in ne["rows"]] == [F(1), F(-1), F(-11, 4), F(-15, 2), F(-195, 16), F(-159, 8)]
    assert ne["rows"][-1]["cum_gamma"] == F(-159, 8) < 0
    seq = [r["gamma_g"] for r in ne["rows"]]
    assert not all(seq[i] <= seq[i + 1] for i in range(len(seq) - 1))
    na = lc.lin_saturation(F(1, 2), 6, False, True)
    assert [r["gamma_g"] for r in na["rows"]] == [F(-3), F(-6), F(-9), F(-12), F(-15), F(-18)]
    assert [r["cum_gamma"] for r in na["rows"]] == [F(-3), F(-9), F(-18), F(-30), F(-45), F(-63)]
    assert na["rows"][-1]["cum_gamma"] == F(-63) == -3 * 6 * 7 // 2


def test_lin_multigen_zero_transfer_history():
    rows = lc.lin_zero_transfer_history((1, 2, 3), m=2)
    assert [r["g"] for r in rows] == [1, 2, 3]
    for r in rows:
        assert r["tau_hist"] == 0
        assert r["g_max"] == 0 and r["g_min"] == 0
    assert sum(r["g_max"] for r in rows) == 0
    out = RUN["lineage_rsi"]["lineage_zero_transfer"]
    assert [F(r["tau_hist"]["exact"]) for r in out["rows"]] == [0, 0, 0]
    assert [F(r["g_max"]["exact"]) for r in out["rows"]] == [0, 0, 0]
    assert F(out["Gamma_3_max"]["exact"]) == 0


def test_lin_cost_threshold_iff():
    r = lc.lin_gate_expectation(("T", "T", "T"))
    rm = lc.lin_gate_expectation(("T", "N", "T"))
    c_star = r["expectation"] / 3
    assert c_star == F(189, 128)
    assert rm["expectation"] / 3 == F(113, 128)
    # "当且仅当"由符号检验：净增益 = E - 3c
    for c in (F(0), c_star - F(1, 100), c_star, c_star + F(1, 100)):
        assert ((r["expectation"] - 3 * c) > 0) == (c < c_star)
    for c in (F(0), F(1), F(100)):
        assert (rm["no_gate_gamma"] - 3 * c) < 0      # 无验证混合任意 c>=0 净<0


def test_lin_d4_margin_facts():
    d4 = lc.d4_margin_facts()
    assert d4["e_upper"] == F(11, 4)
    assert d4["e4_upper"] == F(14641, 256) < 60
    assert d4["e4_upper_lt_60"] is True and d4["sqrt2_gt_7_5"] is True
    assert d4["c_m_lower_bound"] == F(7, 5)
    assert d4["d4_threshold_lower_bound"] == F(19, 10) > d4["toy_true_gain_u"] == 1
    assert d4["d4_threshold_exceeds_true_gain"] is True
    assert d4["alpha_union_proxy"] == F(13, 256) > d4["alpha_over_G"] == F(1, 60)
    assert d4["toy_alpha_exceeds_alpha_over_G"] is True
    # 事实本身可证伪：若阈值 <= u 则标志为 False
    d4_fake = lc.d4_margin_facts(delta=F(1, 100), u=F(1))
    assert d4_fake["d4_threshold_lower_bound"] == F(1, 100) + F(7, 5) == F(141, 100)
    assert d4_fake["d4_threshold_exceeds_true_gain"] is True
    d4_big = lc.d4_margin_facts(u=F(3))
    assert d4_big["d4_threshold_exceeds_true_gain"] is False   # 19/10 < 3


def test_lin_section_negative_injection_catches_forced_true():
    """M4 类变异（check 谓词写成恒真）的灵敏度：注入 sat_rho=2（无有限极限）时饱和 check 必须为 False。"""
    chk_good = lc.Checks()
    lc.lineage_section(chk_good)
    sat_good = [it for it in chk_good.items if it["name"].startswith("LIN 饱和")]
    assert len(sat_good) == 1 and sat_good[0]["passed"] is True
    chk_bad = lc.Checks()
    lc.lineage_section(chk_bad, sat_rho=F(2))
    sat_bad = [it for it in chk_bad.items if it["name"].startswith("LIN 饱和")]
    assert len(sat_bad) == 1 and sat_bad[0]["passed"] is False
    failed = [it["name"] for it in chk_bad.items if not it["passed"]]
    assert len(failed) == 1 and failed[0].startswith("LIN 饱和")
    assert chk_bad.all_passed() is False
    assert chk_good.all_passed() is True


# ===========================================================================
# 5. A 的 Theorem 2（T1 失效负界）
# ===========================================================================

def test_theorem2_identity_and_strict_bound():
    PX = [F(1, 2), F(1, 4), F(1, 8), F(1, 8)]
    p_s = [F(3, 4)] * 4
    p_t = [F(1, 5), F(3, 10), F(4, 5), F(3, 5)]
    reg = lc.t2_regret_direct(PX, p_s, p_t)
    ident = lc.t2_regret_identity(PX, p_s, p_t)
    assert reg == ident == F(2, 5)
    D = lc.t2_divergence_set(p_s, p_t)
    assert D == [0, 1]
    theta = sum(PX[i] for i in D)
    gamma = min(F(1, 2) - p_t[i] for i in D)
    assert theta == F(3, 4) and gamma == F(1, 5)
    assert reg >= 2 * gamma * theta == F(3, 10) and reg > 0
    out = RUN["theorem2_t1_failure"]["identity_world"]
    assert F(out["Reg_direct"]["exact"]) == F(out["Reg_identity_rhs"]["exact"]) == F(2, 5)
    assert F(out["two_gamma_theta"]["exact"]) == F(3, 10)
    assert out["passed_identity"] is True and out["passed_strict_bound"] is True


def test_theorem2_tight_example():
    PX = [F(1, 2), F(1, 4), F(1, 4)]
    p_s = [F(3, 5)] * 3
    p_t = [F(3, 10), F(3, 10), F(4, 5)]
    reg = lc.t2_regret_direct(PX, p_s, p_t)
    D = lc.t2_divergence_set(p_s, p_t)
    theta = sum(PX[i] for i in D)
    gamma = min(F(1, 2) - p_t[i] for i in D)
    assert D == [0, 1] and theta == F(3, 4) and gamma == F(1, 5)
    assert reg == F(3, 10) == 2 * gamma * theta      # 紧例：Reg 精确等于 2*gamma*theta
    assert reg == lc.t2_regret_identity(PX, p_s, p_t)
    out = RUN["theorem2_t1_failure"]["tight_example"]
    assert out["passed"] is True and F(out["Reg"]["exact"]) == F(3, 10)


def test_theorem2_no_margin_counterexample():
    delta = F(1, 10)
    # eps'=1/50: p_S = 3/5, p_t = 12/25 -> Reg = 1/25, 联合 TV = 3/25
    PX = [F(1)]
    p_s = [F(1, 2) + delta]
    p_t50 = [F(1, 2) - F(1, 50)]
    p_t100 = [F(1, 2) - F(1, 100)]
    reg50 = lc.t2_regret_direct(PX, p_s, p_t50)
    tv50 = lc.t2_tv_joint(PX, p_s, p_t50)
    reg100 = lc.t2_regret_direct(PX, p_s, p_t100)
    tv100 = lc.t2_tv_joint(PX, p_s, p_t100)
    assert p_s == [F(3, 5)] and p_t50 == [F(12, 25)] and p_t100 == [F(49, 100)]
    assert reg50 == F(1, 25) and tv50 == F(3, 25)
    assert reg50 == 2 * F(1, 50) == lc.t2_regret_identity(PX, p_s, p_t50)
    assert reg100 == F(1, 50) and tv100 == F(11, 100)
    assert reg100 / tv100 == F(2, 11) < reg50 / tv50 == F(1, 3)
    assert tv100 >= delta
    # 同 TV=3/25 的配对世界（p_S=31/50, p_t=1/2，平局取 0）：Reg = 0
    p_sb = [F(31, 50)]
    p_tb = [F(1, 2)]
    assert lc.t2_tv_joint(PX, p_sb, p_tb) == tv50 == F(3, 25)
    assert lc.t2_regret_direct(PX, p_sb, p_tb) == 0
    assert lc.t2_regret_identity(PX, p_sb, p_tb) == 0
    out = RUN["theorem2_t1_failure"]["no_margin_counterexample"]
    assert out["passed_values"] is True and out["passed_no_positive_lower_bound"] is True
    pairs = out["pairs"]
    assert F(pairs[0]["Reg"]["exact"]) == F(1, 25) and F(pairs[0]["TV_joint"]["exact"]) == F(3, 25)
    assert F(pairs[0]["legacy_half_abs_diff"]["exact"]) == F(3, 50)
    assert pairs[2]["eps_prime"] == "matched-TV pair"
    assert F(pairs[2]["Reg"]["exact"]) == 0 and F(pairs[2]["TV_joint"]["exact"]) == F(3, 25)


def test_theorem2_sign_agreement_N1():
    PX = [F(1)]
    p_s = [F(3, 5)]
    p_t = [F(4, 5)]
    assert lc.t2_actions(p_s) == lc.t2_actions(p_t) == [1]
    assert lc.t2_regret_direct(PX, p_s, p_t) == 0
    assert lc.t2_tv_joint(PX, p_s, p_t) == F(1, 5) > 0
    out = RUN["theorem2_t1_failure"]["sign_agreement_N1"]
    assert out["passed"] is True and F(out["Reg"]["exact"]) == 0 and F(out["TV_joint"]["exact"]) == F(1, 5)


def test_theorem2_upper_bound():
    PX = [F(1, 2), F(1, 4), F(1, 8), F(1, 8)]
    p_s = [F(3, 4)] * 4
    p_t = [F(1, 5), F(3, 10), F(4, 5), F(3, 5)]
    reg = lc.t2_regret_direct(PX, p_s, p_t)
    tv = lc.t2_tv_joint(PX, p_s, p_t)
    assert tv == F(33, 80)
    a_s = lc.t2_actions(p_s)
    a_t = lc.t2_actions(p_t)
    assert a_s == [1, 1, 1, 1] and a_t == [0, 0, 1, 1]
    Rt_as = lc.t2_risk(PX, p_t, a_s)
    Rs_as = lc.t2_risk(PX, p_s, a_s)
    Rs_at = lc.t2_risk(PX, p_s, a_t)
    assert Rt_as == F(13, 20) and Rs_as == F(1, 4) and Rs_at == F(5, 8)
    assert Rs_as <= Rs_at
    assert Rt_as - Rs_as == F(2, 5) <= tv
    assert reg <= 2 * lc.T2_L * tv == F(33, 40)
    out = RUN["theorem2_t1_failure"]["upper_bound"]
    assert out["passed"] is True and F(out["TV_joint"]["exact"]) == F(33, 80)


# ===========================================================================
# 6. 模块侧量 / JSON 语义断言 / 确定性
# ===========================================================================

def test_n0_table_bounds_match_model_formula():
    """补 M3 的洞：n0_table 的 bound / tau / g_max 必须逐行与模型公式一致（不只看快照）。"""
    rows = RUN["zero_transfer"]["n0_table"]
    assert len(rows) == 16
    for row in rows:
        m = row["m"]
        eps = F(row["eps"]["exact"])
        tau = F(row["tau"]["exact"])
        bound = F(row["bound"]["exact"])
        gmax = F(row["g_max"]["exact"])
        assert bound == F(1, 2) * min(m * eps, F(1))          # 若模块侧 bound 被放大（如 64），此处失败
        assert F(row["m_eps_cap"]["exact"]) == min(m * eps, F(1))
        assert tau == 1 - (1 - eps) ** m
        assert gmax == tau / 4
        assert gmax <= bound
        assert lc.zt_bound_ok(m, eps, tau, gmax) is True
        assert row["passed"] is True
        assert row["n_functions"] == 2 ** (4 ** m)
    # 抽查：m=2, eps=1/4 行
    r = [x for x in rows if x["m"] == 2 and x["eps"]["exact"] == "1/4"][0]
    assert F(r["bound"]["exact"]) == F(1, 4) and F(r["g_max"]["exact"]) == F(7, 64)


def test_json_gate_alpha_and_pb_eta_values():
    """把模块侧 alpha / power / eta / E[Gamma] 写进断言（独立于函数调用，直接读落盘结构）。"""
    lin = RUN["lineage_rsi"]["gate_params"]
    assert F(lin["accept_prob_true_power"]["exact"]) == F(189, 256)
    assert F(lin["type1_alpha"]["exact"]) == F(13, 256)
    assert F(lin["beta"]["exact"]) == F(67, 256)
    assert F(lin["certified_margin_sum"]["exact"]) == F(3)
    assert lin["weights"] == [3, 2, 1]
    scen = {s["name"]: s for s in RUN["lineage_rsi"]["scenarios"]}
    assert F(scen["gate_all_true"]["E_Gamma"]["exact"]) == F(567, 128)
    assert F(scen["gate_mixed_TNT"]["E_Gamma"]["exact"]) == F(339, 128)
    assert F(scen["gate_all_noise"]["E_Gamma"]["exact"]) == F(-117, 128)
    assert [F(g["exact"]) for g in scen["gate_all_true"]["gamma_means"]] == [F(189, 256), F(189, 128), F(567, 256)]
    assert [F(g["exact"]) for g in scen["gate_mixed_TNT"]["gamma_means"]] == [F(189, 256), F(75, 128), F(339, 256)]
    assert F(scen["no_gate_all_true"]["Gamma"]["exact"]) == F(6)
    assert F(scen["no_gate_mixed_TNT"]["Gamma"]["exact"]) == F(-2)
    assert F(scen["no_gate_all_noise"]["Gamma"]["exact"]) == F(-18)
    assert all(s["passed"] is True for s in RUN["lineage_rsi"]["scenarios"])

    # PB：eta_h 与独立二项计算一致且最小
    rmap = lc.pt_risk_map(lc.pt_target_dist(F(1, 2)))
    pb = {row["n"]: row for row in RUN["positive_transfer"]["pac_bayes"]}
    assert sorted(pb.keys()) == [1, 2, 3, 4, 8, 16]
    for n, row in pb.items():
        assert row["passed"] is True
        for h in lc.PT_HYP:
            q = rmap[h]
            d = F(row["eta"][h]["exact"])
            assert row["eta_minimal"][h] is True
            assert _binom_window_prob(q, n, d) >= 1 - F(1, 50)
            if d > 0:
                assert _binom_window_prob(q, n, d - F(1, n)) < 1 - F(1, 50)
            assert d == lc.pt_eta_for_h(q, n, F(1, 50))[0]
        assert F(row["eta_max"]["exact"]) == max(F(row["eta"][h]["exact"]) for h in lc.PT_HYP)
    assert pb[1]["prob_good"]["exact"] == "1"
    assert F(pb[8]["prob_good"]["exact"]) == F(834926649313321, 838860800000000)
    assert F(pb[16]["prob_good"]["exact"]) == F(27586973848648819162604947569, 28147497671065600000000000000)
    assert pb[16]["prob_good_lt_1"] is True and pb[8]["prob_good_lt_1"] is True
    assert pb[16]["eta_max"]["exact"] == "5/16" and pb[16]["eta_max_lt_half"] is True
    assert pb[8]["eta_max"]["exact"] == "1/2" and pb[8]["prob_good_lt_1"] is True
    assert pb[4]["eta_max"]["exact"] == "3/4" and pb[4]["prob_good"]["exact"] == "1"
    nt = RUN["positive_transfer"]["pac_bayes_nontrivial_n16"]
    assert nt["passed"] is True and nt["eta_max"]["exact"] == "5/16"
    # 精确统计量抽查（tight 界在 n=16 的 uniform 先验上）
    assert pb[16]["stats"]["uniform"]["max_excess_tight_all"]["exact"] == "-311/210320"
    assert pb[16]["stats"]["uniform"]["max_excess_on_good"]["exact"] == "-10117/393736"
    assert pb[8]["stats"]["uniform"]["max_excess_on_good"]["exact"] == "-127/1292"
    assert pb[8]["stats"]["Q"]["max_excess_on_good"]["exact"] == "-82/425"


def test_json_certificate_and_transport_and_delta():
    cm = RUN["positive_transfer"]["certificate_margin_02prop3b"]
    assert F(cm["b0"]["exact"]) == F(41, 100)
    assert F(cm["r_s_R_S_Gibbs_Q"]["exact"]) == F(2333, 8020)
    assert F(cm["eps_star"]["exact"]) == F(11665, 16441)
    assert F(cm["lam_cert"]["exact"]) == F(9552, 11665)
    assert F(cm["lam_star_real_delta"]["exact"]) == F(1592, 425)
    assert F(cm["M_B_at_host"]["exact"]) == F(7439, 160400)
    assert F(cm["M_B_at_lam1"]["exact"]) == F(-2113, 80200)
    assert cm["passed_margin"] is True and cm["passed_thresholds_distinct_and_conservative"] is True
    for row in cm["rows"]:
        lam = F(row["lam"]["exact"])
        M = F(row["M_B"]["exact"])
        assert (M > 0) == (lam < F(9552, 11665)) == row["M_B_positive"]

    pt = RUN["positive_transfer"]
    assert pt["transport"]["max_ratio_over_H"]["exact"] == "11/10"
    assert pt["transport"]["C_density_ratio"]["exact"] == "5/4"
    assert pt["tv_bound"]["TV"]["exact"] == "1/20"
    assert pt["tv_bound"]["max_abs_diff_over_H"]["exact"] == "1/40"
    dtab = {r["n"]: r for r in pt["delta_table"]}
    assert F(dtab[0]["Delta"]["exact"]) == F(8277, 80200)
    assert F(dtab[0]["E_uniform"]["exact"]) == F(41, 100)
    assert all(r["passed"] is True for r in pt["delta_table"])
    assert {r["n"]: F(r["Delta"]["exact"]) for r in pt["erm_rule_table"]} == {1: F(47, 640), 2: F(16781, 256000)}
    assert {r["n"]: F(r["max_excess"]["exact"]) for r in pt["transport_prior_bound"]} == {1: F(-77, 1335), 2: F(-1823, 32080)}
    neg = pt["threshold_family"]["negative_example"]
    assert F(neg["Delta"]["exact"]) == F(-81, 10025) and neg["passed"] is True
    th = pt["threshold_family"]["thresholds"]
    assert F(th["n0"]["exact_threshold"]["exact"]) == F(1592, 425)
    assert th["n1"]["crossing"] == "bracket" and th["n2"]["crossing"] == "bracket"
    assert th["n0"]["formula_matches_grid"] is True


def test_json_checks_registry_and_all_passed():
    checks = RUN["checks"]
    assert RUN["summary"] == {"n_checks": 94, "n_passed": 94, "all_passed": True}
    assert len(checks) == 94
    assert all(it["passed"] is True for it in checks)
    names = [it["name"] for it in checks]
    # 各段 check 数：零迁移 36 + 正迁移 23 + 制度不变 17 + 谱系 11 + 定理 2 共 7
    zt = [n for n in names if n.startswith(("ZT ", "Cor 1'"))]
    pt = [n for n in names if n.startswith(("PT ", "02 命"))]
    ii = [n for n in names if n.startswith("II ")]
    lin = [n for n in names if n.startswith("LIN ")]
    t2 = [n for n in names if n.startswith("A 定理 2")]
    assert (len(zt), len(pt), len(ii), len(lin), len(t2)) == (36, 23, 17, 11, 7)
    assert len(zt) + len(pt) + len(ii) + len(lin) + len(t2) == 94
    # 范围声明：自洽玩具与未机检项写进 meta
    sc = RUN["meta"]["scope"]
    assert any("03 Theorem 2" in s for s in sc["self_consistent_toys"])
    assert any("03 Lemma 2" in s for s in sc["self_consistent_toys"])
    assert any("02 Lemma 2" in s for s in sc["not_machine_checked"])
    assert any("Proposition 5" in s for s in sc["not_machine_checked"])
    assert any("A Theorem 2" in s for s in sc["finite_instances_of_theorems"])
    assert any("02 Proposition 3(b)" in s for s in sc["finite_instances_of_theorems"])
    assert any("02 Conjecture 1" in s for s in sc["finite_instances_of_theorems"])


def test_run_all_is_deterministic():
    r2 = lc.run_all()
    s1 = lc.json.dumps(RUN, indent=2, ensure_ascii=False)
    s2 = lc.json.dumps(r2, indent=2, ensure_ascii=False)
    assert s1 == s2
    assert r2["summary"]["all_passed"] is True


def test_module_imports_are_stdlib_only():
    src = (SRC / "lineage_check.py").read_text(encoding="utf-8")
    imports = [ln.strip() for ln in src.splitlines()
               if ln.strip().startswith("import ") or ln.strip().startswith("from ")]
    assert imports
    tops = sorted({ln.split()[1].split(".")[0] for ln in imports})
    assert tops == ["fractions", "json", "math", "pathlib"]
    for bad in ("import random", "import time", "import datetime", "import requests",
                "import urllib", "from random", "from time", "from datetime",
                "from urllib", "from requests", "import socket", "import subprocess"):
        assert bad not in src
    low = src.lower()
    for tok in ("random", "datetime", "requests", "urllib", "socket", "subprocess"):
        assert tok not in low


def test_results_json_matches_fresh_run():
    p = ROOT / "results" / "lineage_check.json"
    assert p.exists()
    on_disk = lc.json.loads(p.read_text(encoding="utf-8"))
    fresh = lc.json.loads(lc.json.dumps(RUN, indent=2, ensure_ascii=False))
    assert on_disk == fresh
    assert "generated_at" not in on_disk.get("meta", {})
    assert on_disk["meta"]["version"].startswith("V2")
