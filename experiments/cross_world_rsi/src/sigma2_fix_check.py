# -*- coding: utf-8 -*-
r"""sigma2_fix_check.py — 《40 σ²/PALR 理论》的 W11 验收修正（notes/43 F1/F2）机检脚本。

默认路径：纯 stdlib（fractions.Fraction），确定性、无 random/time/datetime、不联网、不读外部数据。
做四组检查（A–D）：

  A. 修正式：对任意中心化方向 u，gain(u) = sigma_AM * <u,1>_w^2 / <u,u>_w，
     因此 gain(s_hat)/gain(v) = cos^2_w(s_hat,1)/cos^2_w(v,1)。
     在三个例子上逐位验证（exact Fraction）：
       (i) sigma2=(1,2,6), v=(2/3,1/3,-1), s_hat=(5/3,-2/3,-1)
       (ii) sigma2=(1,4,16), v=(6/7,3/7,-9/7), s_hat=(6/7,3/7,-9/7)（同一方向）
       (iii) 03 数值 sigma2=(933,2898,12850), s_hat=(1.0078,0.7450,-1.7528)（十进制精确有理）
  B. 反例（F1 核心）：例 (i) 中 <s_hat,v>_w = 0（误差与 v 正交）但
     gain(s_hat)/gain(v) = 1445/1421 > 1，而 rho^2_w = 20/29 < 1 —— 恒等式不成立。
  C. F2 闭式：c=1/2 发散 E2 = 21*(3/2)^200 - 20；log10 = 36.540471...；
     并确认 35.218251... = log10((3/2)^200) 只是主项。
  D. JSON 同步：results/40_sigma2_palr_theory.json 的 P6 字段带更正标记与反例，
     且 log10_E2_T 与精确计算一致（容差 1e-9）。

运行：
  & 'C:\Users\MR\anaconda3\python.exe' src/sigma2_fix_check.py
  & 'C:\Users\MR\anaconda3\python.exe' -m pytest -q tests/test_sigma2_fix_check.py
"""

from fractions import Fraction as F
from decimal import Decimal, getcontext
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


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


# ---------------------------------------------------------------------------
# 精确内积与增益
# ---------------------------------------------------------------------------

def setup(sig2):
    K = len(sig2)
    sigma_am = sum(sig2) / K
    w = [s / sigma_am for s in sig2]
    return K, sigma_am, w


def ip_w(u, v, w):
    return sum(u[i] * v[i] * w[i] for i in range(len(w)))


def gain(u, sig2):
    """gain(u) = <u,sigma^2>^2 / sum u_l^2 sigma_l^2（均匀附近的二阶收益）。"""
    num = sum(u[i] * sig2[i] for i in range(len(sig2))) ** 2
    den = sum(u[i] * u[i] * sig2[i] for i in range(len(sig2)))
    return num / den


def cos2_w(u, w):
    ones = [F(1)] * len(w)
    return ip_w(u, ones, w) ** 2 / (ip_w(u, u, w) * ip_w(ones, ones, w))


def rho2_w(u, v, w):
    return ip_w(u, v, w) ** 2 / (ip_w(u, u, w) * ip_w(v, v, w))


# ---------------------------------------------------------------------------
# A/B. 修正式与反例
# ---------------------------------------------------------------------------

def check_identity(C):
    cases = [
        ("case1_sigma_1_2_6",
         [F(1), F(2), F(6)],
         [F(2, 3), F(1, 3), F(-1)],
         [F(5, 3), F(-2, 3), F(-1)]),
        ("case2_sigma_1_4_16",
         [F(1), F(4), F(16)],
         [F(6, 7), F(3, 7), F(-9, 7)],
         [F(6, 7), F(3, 7), F(-9, 7)]),
        ("case3_03_values",
         [F(933), F(2898), F(12850)],
         [F(1), F(-1), F(0)],
         [F("1.0078"), F("0.7450"), F("-1.7528")]),
    ]
    out = {}
    for name, sig2, v, sh in cases:
        K, am, w = setup(sig2)
        gr = gain(sh, sig2) / gain(v, sig2)
        rhs = cos2_w(sh, w) / cos2_w(v, w)
        C.check("A_%s_centered_s_hat" % name, sum(sh) == 0, frac_str(sum(sh)))
        C.check("A_%s_centered_v" % name, sum(v) == 0, frac_str(sum(v)))
        C.check("A_%s_gain_equals_cos2_ratio" % name, gr == rhs,
                "gain_ratio=%s cos2_ratio=%s" % (frac_str(gr), frac_str(rhs)))
        # 也可直接从 gain(u)=sigma_AM*<u,1>_w^2/<u,u>_w 验证
        lhs_formula = am * ip_w(sh, [F(1)] * K, w) ** 2 / ip_w(sh, sh, w)
        C.check("A_%s_gain_formula" % name, lhs_formula == gain(sh, sig2),
                "sigma_AM*cos2_w(s,1)*<1,1>_w")
        out[name] = {
            "gain_ratio": frac_str(gr), "gain_ratio_float": float(gr),
            "cos2_ratio": frac_str(rhs), "rho2_w": frac_str(rho2_w(sh, v, w)),
            "rho2_w_float": float(rho2_w(sh, v, w)),
            "inner_w_s_v": frac_str(ip_w(sh, v, w)),
            "identity_holds": gr == rhs,
        }
    # §B. 反例的核心断言
    sig2, v, sh = [F(1), F(2), F(6)], [F(2, 3), F(1, 3), F(-1)], [F(5, 3), F(-2, 3), F(-1)]
    K, am, w = setup(sig2)
    # 2026-12-25 复核订正：该反例与 v 的 w-内积为 20/9（非正交）；恒等式否证不依赖正交性。
    C.check("B_counterexample_inner_20_9", ip_w(sh, v, w) == F(20, 9),
            "inner_w(s_hat,v)=%s" % frac_str(ip_w(sh, v, w)))
    C.check("B_counterexample_gain_ratio_1445_1421",
            gain(sh, sig2) / gain(v, sig2) == F(1445, 1421),
            frac_str(gain(sh, sig2) / gain(v, sig2)))
    C.check("B_counterexample_gain_ratio_gt_1",
            gain(sh, sig2) / gain(v, sig2) > 1, "1.0169 > 1 (noise increased ratio)")
    C.check("B_counterexample_rho2_20_29", rho2_w(sh, v, w) == F(20, 29),
            frac_str(rho2_w(sh, v, w)))
    C.check("B_counterexample_rho2_ne_gain_ratio",
            rho2_w(sh, v, w) != gain(sh, sig2) / gain(v, sig2), "20/29 != 1445/1421")
    # 真正交例：否证「正交 ⇒ 增益 0」
    so = [F(1), F(-1), F(0)]
    C.check("B_orthogonal_inner_zero", ip_w(so, v, w) == 0,
            "inner_w((1,-1,0),v)=%s" % frac_str(ip_w(so, v, w)))
    C.check("B_orthogonal_gain_ratio_5_49",
            gain(so, sig2) / gain(v, sig2) == F(5, 49),
            frac_str(gain(so, sig2) / gain(v, sig2)))
    C.check("B_orthogonal_gain_nonzero", gain(so, sig2) > 0, "gain ratio 5/49 != 0")
    # 最优方向 centered(1/sigma^2) 的增益比 1.1020 > 1
    inv = [F(1) / s for s in sig2]
    m = sum(inv) / K
    opt = [x - m for x in inv]
    C.check("B_optimal_direction_ratio_54_49",
            gain(opt, sig2) / gain(v, sig2) == F(54, 49),
            frac_str(gain(opt, sig2) / gain(v, sig2)))
    return out


# ---------------------------------------------------------------------------
# C. F2 闭式
# ---------------------------------------------------------------------------

def check_e2_closed_form(C):
    E2 = F(3, 2) ** 200 + F(25, 4) * 4 * (F(1) - F(3, 2) ** 200) / (1 - F(9, 4))
    closed = 21 * F(3, 2) ** 200 - 20
    C.check("C_E2_closed_form_equal", E2 == closed, "E2 == 21*(3/2)^200 - 20")
    C.check("C_E2_positive_huge", E2 > 10 ** 35, "diverges")
    getcontext().prec = 60
    log10 = (Decimal(closed.numerator).ln() / Decimal(10).ln()
             - Decimal(closed.denominator).ln() / Decimal(10).ln())
    C.check("C_log10_E2_36_5404", abs(log10 - Decimal("36.540471105870167")) < Decimal("1e-9"),
            str(log10))
    lead = 200 * Decimal("1.5").ln() / Decimal(10).ln()
    C.check("C_leading_term_log10", abs(lead - Decimal("35.21825181113625")) < Decimal("1e-12"),
            str(lead))
    C.check("C_draft_was_leading_term", Decimal("35.21825181113625") < log10,
            "draft value = leading term only")
    return {"E2_digits": len(str(closed)), "log10_E2": str(log10), "log10_lead": str(lead)}


# ---------------------------------------------------------------------------
# D. JSON 同步
# ---------------------------------------------------------------------------

def check_json(C):
    p = ROOT / "results" / "40_sigma2_palr_theory.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    p6 = [r for r in d["theory"]["results"] if r["id"] == "P6"][0]
    C.check("D_P6_corrected", p6.get("status") == "CORRECTED 2026-12-25 (notes/43 F1)", p6.get("status", ""))
    C.check("D_P6_statement_has_cos2", "cos^2_w" in p6["statement"], "")
    ce = p6.get("counterexample", {})
    C.check("D_P6_counterexample_ratio", ce.get("gain_ratio") == "1445/1421", ce.get("gain_ratio", ""))
    C.check("D_P6_counterexample_rho2", ce.get("rho2_w") == "20/29", ce.get("rho2_w", ""))
    div = d["toy_exact"]["schedules"]["palr_linear_diverge"]
    C.check("D_div_log10_E2", abs(div.get("log10_E2_T", 0) - 36.54047110587017) < 1e-9,
            str(div.get("log10_E2_T")))
    C.check("D_div_has_log10_r_to_2T", div.get("log10_r_to_2T") == 35.21825181113625, "")
    C.check("D_corrections_log", "corrections_2026_12_25" in d, "")
    pr3 = [x for x in d["predictions"] if x["id"] == "P3"][0]
    C.check("D_P3_corrected", "cos^2_w" in pr3["falsifiable"] and "NOT rho^2" in pr3["falsifiable"], "")
    return {"json_p6_status": p6.get("status")}


# ---------------------------------------------------------------------------
# run_all
# ---------------------------------------------------------------------------

def run_all():
    C = Checks()
    A = check_identity(C)
    Cc = check_e2_closed_form(C)
    D = check_json(C)
    return {
        "schema": "sigma2_fix_check",
        "purpose": "W11 verification fixes (notes/43 F1/F2) for notes/40",
        "arguments": A,
        "e2_closed_form": Cc,
        "json_sync": D,
        "checks": C.items,
        "all_passed": C.all_passed(),
    }


if __name__ == "__main__":
    res = run_all()
    n = len(res["checks"])
    ok = sum(1 for c in res["checks"] if c["passed"])
    print("checks: %d/%d passed; all_passed=%s" % (ok, n, res["all_passed"]))
    for c in res["checks"]:
        if not c["passed"]:
            print("FAIL:", c["name"], c["detail"])
    if "--json" in sys.argv:
        print(json.dumps(res, ensure_ascii=False, indent=1))
    sys.exit(0 if res["all_passed"] else 1)
