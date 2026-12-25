# -*- coding: utf-8 -*-
r"""pytest 检查：src/foundation_check.py（notes/44 社会聚合 + 45 有限样本/无限类 + 46 公理依赖表）
的检查项全通过，并核对关键精确数值（Fraction/Decimal）。

纯 stdlib、确定性、不写文件（run_all 不写盘；写盘只在 main()）。
运行：  & 'C:\Users\MR\anaconda3\python.exe' -m pytest -q tests/test_foundation_check.py
"""

import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import foundation_check as fc  # noqa: E402

RUN = fc.run_all()


def test_all_checks_passed_and_count():
    bad = [c for c in RUN["checks"] if not c["passed"]]
    assert bad == []
    assert RUN["all_passed"] is True
    assert len(RUN["checks"]) == 52


def test_checks_predicate_sensitivity():
    C = fc.Checks()
    assert C.check("ok", True) is True
    assert C.check("bad", False) is False
    assert C.items[1]["passed"] is False
    assert C.all_passed() is False


def test_group_a_counterexample():
    g = RUN["group_a"]
    assert g["pi1"] == ["1/10", "1/60", "53/60"]
    assert g["pi2"] == ["3/10", "41/60", "1/60"]
    assert g["delta1"] == "-1/2"
    assert g["delta2"] == "-1/2"
    assert g["pool"] == ["54/101", "41/202", "53/202"]
    assert g["delta_pool"] == "1/2"
    assert g["pool_A"] == ["108/41", "108/53"]
    assert g["delta_linear_mixture"] == "-1/2"


def test_group_b_robustness():
    g = RUN["group_b"]
    assert g["grid_points"] == 561
    assert g["viol_weak"] == 0
    assert g["viol_strong"] == 0
    assert g["viol_pool"] == 0
    assert g["weak_true"] == 216
    assert g["strong_true"] == 99
    assert g["pool_pairs"] == 8


def test_group_c_manipulation():
    g = RUN["group_c"]
    assert g["delta_uniform"] == "0/1"
    assert g["delta_report_hstar"] == "1/2"
    assert g["delta_report_worst"] == "-1/2"


def test_group_d_communication():
    g = RUN["group_d"]
    assert g["associative"] is True
    assert g["idempotent"] is False
    assert g["m_pool"] == "108/41"
    assert g["m_pool2"] == "11664/1681"
    assert F(g["m_pool2"]) == F(g["m_pool"]) ** 2
    assert g["delta_pool"] == "1/2"
    assert g["delta_pool2"] == "1/2"


def test_group_e_finite_sample_table():
    g = RUN["group_e"]
    assert g["beta"] == "1/20"
    assert g["ln_inv_beta"] == "2.995732"
    rows = g["rows"]
    assert [r["m"] for r in rows] == [10, 50, 200, 1000, 5000]
    assert [r["m_eps_hi"] for r in rows] == ["2.5887", "2.9078", "2.9734", "2.9912", "2.9948"]
    assert rows[0]["eps_hi"] == "0.258866"
    assert rows[4]["eps_hi"] == "0.000599"
    assert all(r["cap_min1"] == "1.0000" for r in rows)
    # 递减 ε、递增 m·ε、均 < ln(1/β)
    assert all(float(rows[i]["eps_hi"]) > float(rows[i + 1]["eps_hi"]) for i in range(4))
    assert all(float(r["m_eps_hi"]) < float(g["ln_inv_beta"]) for r in rows)


def test_group_f_strong_threshold_convex():
    g = RUN["group_f"]
    assert g["grid_size"] == 276
    assert g["hits"] == 155
    assert g["violations"] == 0
    assert g["equality_hits"] == 1


def test_group_g_simultaneity():
    g = RUN["group_g"]
    assert g["alpha"] == "1/20"
    assert g["alpha_prime_G8"] == "0.0063912"
    fw = {r["G"]: r["fwer_float"] for r in g["rows"]}
    assert fw[1] == "0.0500000000"
    assert fw[2] == "0.0493750000"
    assert fw[8] == "0.0489198156"
    assert fw[32] == "0.0488077709"
    # 单调递减
    vals = [r["fwer_float"] for r in g["rows"]]
    assert all(float(vals[i]) > float(vals[i + 1]) for i in range(len(vals) - 1))


def test_group_h_anchors():
    g = RUN["group_h"]
    a = g["anchors"]
    assert a["01_R3.1_alternating_gain"] == 5
    assert a["03_negative_transfer"] == "1/6"
    assert a["03_residual_negative"] == "1/15"
    assert a["27_C1_delta"] == "-6/25"
    assert a["27_C3_same_p_diff_sign"] == ["-6/25", "33/200"]
    assert a["40_c_half_divergence"] == "log10_E2=36.5405"
    assert a["42_modifiable_root_B1"] == "1/1"
    assert a["44_pool_gain"] == "1/2"
    assert g["n_axioms"] == 10
    assert len(g["axioms"]) == 10
    assert g["axioms"][0] == "A1_T1_T2"
    assert g["axioms"][-1] == "A10_indep_regime"


def test_group_i_sample_cost():
    g = RUN["group_i"]
    rows = {r["G"]: r for r in g["rows"]}
    assert rows[1]["n_j"] == 600 and rows[1]["N_G"] == 600
    assert rows[2]["n_j"] == 738 and rows[2]["N_G"] == 1476
    assert rows[8]["n_j"] == 1016 and rows[8]["N_G"] == 8128
    assert rows[32]["n_j"] == 1293 and rows[32]["N_G"] == 41376
    assert rows[1]["ln_G_over_alpha"] == "2.995732"
    assert rows[8]["ln_G_over_alpha"] == "5.075174"


def test_delta_bruteforce_matches_closed_form():
    """独立复核：闭式 delta 与暴力 argmax 枚举在若干先验上一致（精确 Fraction）。"""
    cases = [
        ((F(1, 10), F(1, 60), F(53, 60)), 3, F(1, 2), 1),
        ((F(3, 10), F(41, 60), F(1, 60)), 3, F(1, 2), 1),
        ((F(54, 101), F(41, 202), F(53, 202)), 3, F(1, 2), 1),
        ((F(5, 12), F(0), F(7, 12)), 3, F(2, 5), 2),
        ((F(2, 5), F(3, 10), F(3, 10)), 3, F(1, 2), 3),
    ]
    for pi, N, gamma, n in cases:
        assert fc.delta(pi, N, gamma, n) == fc.delta_bruteforce(pi, N, gamma, n)


def test_pool_product_basic_properties():
    pi1 = (F(1, 10), F(1, 60), F(53, 60))
    pi2 = (F(3, 10), F(41, 60), F(1, 60))
    assert fc.pool_product(pi1, pi2) == fc.pool_product(pi2, pi1)
    assert sum(fc.pool_product(pi1, pi2)) == 1
    # 比值乘性：pooled A_j = A_j(1)*A_j(2)
    pl = fc.pool_product(pi1, pi2)
    assert fc.ratios(pl)[0] == fc.ratios(pi1)[0] * fc.ratios(pi2)[0]
    assert fc.ratios(pl)[1] == fc.ratios(pi1)[1] * fc.ratios(pi2)[1]
