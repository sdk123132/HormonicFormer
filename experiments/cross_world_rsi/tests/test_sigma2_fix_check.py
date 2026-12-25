# -*- coding: utf-8 -*-
r"""pytest 检查：src/sigma2_fix_check.py —— notes/40 Proposition 6 修正式的精确验证。

覆盖：修正式 gain(ŝ)/gain(v) = cos²_w(ŝ,1)/cos²_w(v,1) 在三例逐位成立；
反例 1445/1421 与 20/29 不等；真正交例 5/49；F2 的 E₂ 闭式与 log10；
results/40 JSON 的更正标记与反例字段一致。

纯 stdlib、确定性、不写文件（run_all 不写盘）。
运行：  & 'C:\Users\MR\anaconda3\python.exe' -m pytest -q tests/test_sigma2_fix_check.py
"""

import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import sigma2_fix_check as sc  # noqa: E402

RUN = sc.run_all()


def test_all_checks_passed_and_count():
    bad = [c for c in RUN["checks"] if not c["passed"]]
    assert bad == []
    assert RUN["all_passed"] is True
    assert len(RUN["checks"]) == 34


def test_identity_holds_case1():
    a = RUN["arguments"]["case1_sigma_1_2_6"]
    assert a["gain_ratio"] == "1445/1421"
    assert a["cos2_ratio"] == "1445/1421"
    assert a["identity_holds"] is True
    assert a["rho2_w"] == "20/29"
    assert a["rho2_w_float"] < 1 < a["gain_ratio_float"]


def test_identity_holds_case2_and_case3():
    a2 = RUN["arguments"]["case2_sigma_1_4_16"]
    assert a2["identity_holds"] is True
    assert a2["gain_ratio"] == a2["cos2_ratio"]
    a3 = RUN["arguments"]["case3_03_values"]
    assert a3["identity_holds"] is True
    assert a3["gain_ratio"] == a3["cos2_ratio"]


def test_counterexample_values():
    sig2, v, sh = [F(1), F(2), F(6)], [F(2, 3), F(1, 3), F(-1)], [F(5, 3), F(-2, 3), F(-1)]
    K, am, w = sc.setup(sig2)
    assert sc.ip_w(sh, v, w) == F(20, 9)
    assert sc.gain(sh, sig2) / sc.gain(v, sig2) == F(1445, 1421)
    assert sc.rho2_w(sh, v, w) == F(20, 29)
    assert sc.rho2_w(sh, v, w) != sc.gain(sh, sig2) / sc.gain(v, sig2)


def test_orthogonal_example_and_optimal_direction():
    sig2, v = [F(1), F(2), F(6)], [F(2, 3), F(1, 3), F(-1)]
    K, am, w = sc.setup(sig2)
    so = [F(1), F(-1), F(0)]
    assert sc.ip_w(so, v, w) == 0
    assert sc.gain(so, sig2) / sc.gain(v, sig2) == F(5, 49)
    assert sc.gain(so, sig2) > 0
    inv = [F(1) / s for s in sig2]
    m = sum(inv) / K
    opt = [x - m for x in inv]
    assert sc.gain(opt, sig2) / sc.gain(v, sig2) == F(54, 49)


def test_e2_closed_form():
    e = RUN["e2_closed_form"]
    assert e["log10_E2"] == "36.5404711058701676842650458679722079865691757663725163717271"
    assert e["log10_lead"] == "35.2182518111362516" or e["log10_lead"].startswith("35.218251811136")
    C = sc.Checks()
    assert sc.check_e2_closed_form(C)["E2_digits"] == 159


def test_json_sync():
    d = RUN["json_sync"]
    assert d["json_p6_status"] == "CORRECTED 2026-12-25 (notes/43 F1)"
