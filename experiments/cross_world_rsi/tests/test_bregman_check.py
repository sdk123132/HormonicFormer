# -*- coding: utf-8 -*-
r"""pytest 检查：src/bregman_check.py 的精确 toy、定理/命题恒等式、F1/F2 反例、01 只读数据核对、切片/pooled 差值。

纯 stdlib、确定性、不 import torch、不写文件。
运行：  & 'C:\Users\MR\anaconda3\python.exe' -m pytest -q tests/test_bregman_check.py
"""

import sys
from decimal import Decimal as D
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import bregman_check as bc  # noqa: E402

RUN = bc.run_all()


def test_all_checks_passed_and_count():
    bad = [c for c in RUN["checks"] if not c["passed"]]
    assert bad == []
    assert RUN["all_passed"] is True
    assert len(RUN["checks"]) == 29


def test_checks_predicate_sensitivity():
    C = bc.Checks()
    assert C.check("ok", True) is True
    assert C.check("bad", False) is False
    assert len(C.items) == 2
    assert C.items[1]["passed"] is False


def test_toy_ex1_exact_values():
    e = RUN["toy"]["ex1"]
    assert e["logits_standard"] == ["2", "3", "0"]
    assert e["D_quad"] == ["0", "1/2", "2"]
    assert e["logits_bregman_minusD_over_T"] == ["0", "-1/4", "-1"]
    assert e["logits_direct"] == ["1", "3/4", "0"]
    assert e["rowshift"] == "1"
    assert e["match_up_to_row_const"] is True
    assert e["softmax_standard"] == [0.259496, 0.705385, 0.035119]
    assert e["softmax_bregman"] == [0.465836, 0.362793, 0.171371]
    assert e["argmax_standard_1based"] == 2 and e["argmax_bregman_1based"] == 1
    assert e["entropy_standard"] == 0.713866 and e["entropy_bregman"] == 1.025992


def test_toy_ex2_exact_values():
    e = RUN["toy"]["ex2"]
    assert abs(e["D_kq_k1"] - 0.6201145070) < 1e-9
    assert abs(e["D_qk_k1"] - 0.6109440717) < 1e-9
    assert abs(e["asym_k1"] - 0.0091704353) < 1e-9
    assert abs(e["D_kq_k2"] - 2.4337808305) < 1e-9
    assert abs(e["D_qk_k2"] - 2.3278133255) < 1e-9
    assert abs(e["s_direct"] - (-1.3132616875)) < 1e-9
    assert e["s_direct"] == e["s_decomp"]
    assert abs(e["h"] - 0.8132616875) < 1e-9
    assert abs(e["h_bound"] - 0.3132616875) < 1e-9


def test_toy_ex3_kl_identity_exact_to_decimal():
    e = RUN["toy"]["ex3"]
    assert abs(e["KL_direct"] - 0.261521964215) < 1e-11
    assert D(e["abs_diff"]) < D("1e-40")
    assert D(e["tilt_max_err"]) < D("1e-45")


def test_theorem_identities_numeric():
    ident = RUN["identities"]
    assert D(ident["worst_T1"]) < D("1e-40")
    assert D(ident["worst_T2"]) < D("1e-40")
    assert D(ident["worst_T5_KL"]) < D("1e-40")
    assert ident["P7_max_ratio_to_1_8_bound"] <= 1.0


def test_t2_lower_bound_and_b_residual_direct():
    # 直接独立核对：b != 0 时 s_psi + sum sigma(z_q) b == q.k - 0.5||k||^2 - sum h_m
    w = [(D("0.3"), D("-0.7")), (D("0.5"), D("0.2"))]
    b = [D("0.4"), D("-0.3")]
    q = (D("0.6"), D("-0.2"))
    k = (D("1.1"), D("0.9"))
    gq = bc.grad_fam(w, b, q)
    s_psi = sum(gi * ki for gi, ki in zip(gq, k)) - bc.psi_fam(w, b, k)
    s0 = sum(qi * ki for qi, ki in zip(q, k)) - sum(ki * ki for ki in k) / 2
    hsum = D(0)
    bterm = D(0)
    for wm, bm in zip(w, b):
        zq = sum(a * c for a, c in zip(wm, q)) + bm
        zk = sum(a * c for a, c in zip(wm, k)) + bm
        hm = bc.sp(zk) - bc.sig(zq) * zk
        assert hm >= (D(1) + (-abs(zk)).exp()).ln() - D("1e-50")
        assert hm <= D(2).ln() + abs(zk) + D("1e-50")
        hsum += hm
        bterm += bc.sig(zq) * bm
    assert abs(s_psi - (s0 - hsum - bterm)) < D("1e-50")
    assert s_psi + bterm <= s0 + D("1e-50")


def test_f1_f2_counterexample_and_anchor():
    f = RUN["f1f2"]
    assert abs(f["F1_scores"][0] - 1.231059) < 1e-6
    assert abs(f["F1_scores"][1] - 2.462117) < 1e-6
    assert abs(f["F2_c_eq_psi_scores"][0] - 1.731059) < 1e-6
    assert abs(f["F2_c_eq_psi_scores"][1] - 3.462117) < 1e-6
    assert abs(f["difference"][0] - 0.5) < 1e-6
    assert abs(f["difference"][1] - 1.0) < 1e-6
    assert f["grad_psi_0"] == [0.5, 0.0]
    assert abs(f["psi_0"] - 0.693147) < 1e-6


def test_p01_g2_g1_and_s3_numbers():
    p = RUN["p01"]
    if not all(p["available"].values()):
        import pytest
        pytest.skip("01 checkpoints not found")
    assert abs(p["g2"]["trained"] - 221.92853041208267) < 1e-9
    assert abs(p["g2"]["frozen"] - 24.35685365462917) < 1e-9
    assert abs(p["g2"]["psi_zero"] - 648.660103475646) < 1e-9
    assert p["g2"]["ratio_matches_9_1115"] is True
    assert p["g1"]["mean"] == 0.579044
    assert p["g1"]["min"] == 0.1984 and p["g1"]["min_layer"] == 11
    assert p["g1"]["max"] == 0.9732 and p["g1"]["max_layer"] == 6
    s3 = p["s3"]
    assert s3["n"] == 995
    assert round(s3["first10_mean"], 4) == 6.4633
    assert s3["loss_min"] == 5.227124214172363 and s3["loss_min_idx"] == 988
    assert s3["loss_max"] == 6.685567855834961 and s3["loss_max_idx"] == 48
    assert s3["grad_max_idx"] == 959 and round(s3["grad_max"], 4) == 0.4784
    assert s3["grad_median"] == 0.0615 and s3["grad_mean"] == 0.067185
    assert s3["any_nan"] is False and s3["any_grad_ge_1"] is False
    assert s3["val_ppls_len"] == 0


def test_slice_vs_pooled_relative_deltas():
    sv = RUN["slice_vs_pooled"]
    assert sv["available"] is True
    assert abs(sv["ratio_zero"] - 0.816) < 0.01
    assert abs(sv["ratio_trained"] - 0.660) < 0.01
    assert abs(sv["std_slice_over_pooled_ppl"] - 1.852) < 0.01
    assert abs(sv["trained_slice_over_pooled_ppl"] - 0.873) < 0.01
