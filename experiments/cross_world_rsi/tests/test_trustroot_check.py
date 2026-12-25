# -*- coding: utf-8 -*-
r"""pytest 检查：src/trustroot_check.py 的定理 B 表、B_max 反解、二项分布、反例、worked example、
终止性、账本回滚的精确数值与检查项全通过。

纯 stdlib、确定性、不写文件（run_all 不写盘；写盘只在 main()）。
运行：  & 'C:\Users\MR\anaconda3\python.exe' -m pytest -q tests/test_trustroot_check.py
"""

import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import trustroot_check as tc  # noqa: E402

RUN = tc.run_all()


def test_all_checks_passed_and_count():
    bad = [c for c in RUN["checks"] if not c["passed"]]
    assert bad == []
    assert RUN["all_passed"] is True
    assert len(RUN["checks"]) == 68


def test_checks_predicate_sensitivity():
    C = tc.Checks()
    assert C.check("ok", True) is True
    assert C.check("bad", False) is False
    assert len(C.items) == 2
    assert C.items[1]["passed"] is False
    assert C.all_passed() is False


def test_frac_helpers():
    assert tc.frac_str(F(39, 400)) == "39/400"
    assert tc.frac_str(F(1)) == "1/1"
    assert tc.ffloat(F(1, 4)) == 0.25


def test_theorem_b_table_values():
    rows = {r["B"]: r for r in RUN["theorem_b_table"]}
    assert rows[1]["union_bound"] == "1/20"
    assert rows[2]["union_bound"] == "1/10"
    assert rows[2]["exact_independent"] == "39/400"
    assert rows[3]["exact_independent"] == "1141/8000"
    assert rows[4]["union_bound"] == "1/5"
    assert rows[4]["exact_independent"] == "29679/160000"
    assert rows[8]["exact_independent"] == "8616436959/25600000000"
    assert rows[32]["union_bound"] == "1/1"
    assert abs(rows[32]["exact_independent_float"] - 0.8062885155414988) < 1e-15
    assert abs(rows[16]["exact_independent_float"] - 0.5598733313482342) < 1e-15
    assert abs(rows[64]["exact_independent_float"] - 0.9624758607888839) < 1e-15


def test_bmax_table():
    rows = RUN["bmax_table"]
    for r in rows:
        assert r["conservative"] is True
        assert r["exact_bmax"] >= r["union_floor"]
    pick = lambda e, a: [r for r in rows if r["eps"] == e and r["alpha_v"] == a][0]
    assert pick("1/20", "1/20")["exact_bmax"] == 1
    assert pick("1/10", "1/20")["exact_bmax"] == 2
    assert pick("1/5", "1/20")["exact_bmax"] == 4
    assert pick("1/20", "1/200")["exact_bmax"] == 10
    assert pick("1/5", "1/200")["exact_bmax"] == 44
    assert pick("1/5", "1/200")["union_floor"] == 40
    assert pick("1/2", "1/20")["exact_bmax"] == 13
    assert pick("1/2", "1/20")["union_floor"] == 10


def test_binomial_B4():
    b = RUN["binomial_B4"]
    assert b["p_k"] == ["130321/160000", "6859/40000", "1083/80000", "19/40000", "1/160000"]
    assert b["sum"] == "1/1"
    assert b["E_K"] == "1/5"
    assert b["P_ge_1"] == "29679/160000"


def test_counterexample_modifiable_root():
    ce = RUN["counterexample_modifiable"]
    assert ce["risk_modifiable_root_B1"] == "1/1"
    assert ce["bound_B1_alpha_1_20"] == "1/20"
    assert ce["mu_bad_accept_all"] == "1/4"
    assert ce["mu_bad_fixed_root"] == "0/1"


def test_worked_example():
    we = RUN["worked_example"]
    assert we["mu_A_V"] == "1/2"
    assert we["mu_bad_all"] == "1/4"
    assert we["mu_safe"] == "3/4"
    assert we["chi_C"] == "1/1"
    assert we["chi_Sound"] == "1/2"
    ap = we["approx_sound_av_1_8"]
    assert ap["B2_union"] == "1/4" and ap["B2_exact"] == "15/64"
    assert ap["B4_union"] == "1/2" and ap["B4_exact"] == "1695/4096"


def test_theorem_c_termination():
    t = RUN["theorem_c"]
    assert t["trace"] == [0, 1, 2, 3]
    assert t["steps"] == 3 and t["r0"] == 3
    assert t["cycle"] == [1, 0, 1, 0, 1, 0]


def test_prop_d_rollback():
    p = RUN["prop_d"]
    assert p["states"] == [0, 1, 2, 4]
    assert p["x_after_rollback"] == 2
    assert p["tamper_detected"] is True
    assert p["tamper_chain"] != p["hs"]
