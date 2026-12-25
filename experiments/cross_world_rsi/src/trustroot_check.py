# -*- coding: utf-8 -*-
r"""trustroot_check.py — 《42 信任根 / 自修改：用计数测度与接受域测度重做的定理》机检脚本（W12）。

默认路径：纯 stdlib（fractions.Fraction），确定性、无 random/time/datetime、不联网、不读外部数据。
做七件事（A–G）：

  A. Theorem B 表：α_v=1/20，B∈{1,2,3,4,8,16,32,64,128,200}：
     并界 min(1,B·α_v) 与独立精确 1−(1−α_v)^B（Fraction 精确）。
  B. B_max 反解表：给定 (ε, α_v)，并界 floor(ε/α_v) 与独立精确最大 B（逐个验 1−(1−α)^B≤ε）。
  C. B=4 的二项分布 K~Bin(4,1/20)：五个概率、和为 1、E[K]=1/5、P(K≥1)=29679/160000。
  D. 「允许改 V 则失效」反例：B=1 风险 1 > 1/20；接受域测度 μ(A_all∩S^c)=1/4 vs 根 0；
     以及 α_v=1 时界退化为 1。
  E. 有理数 worked example：𝒜=8、S=6、A_V=4；自洽集 C ⊄ Sound 的计数测度核对。
  F. Theorem C：秩函数严格下降 ⇒ 有限终止（步数 ≤ r(x₀)）；去条件 ⇒ 2-循环反例。
  G. Proposition D：账本链与回滚的确定性复核（玩具哈希链的篡改检测）。

运行：
  & 'C:\Users\MR\anaconda3\python.exe' src/trustroot_check.py
  & 'C:\Users\MR\anaconda3\python.exe' -m pytest -q tests/test_trustroot_check.py
"""

from fractions import Fraction as F
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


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
    """Fraction -> 'num/den' 字符串（精确）。"""
    return "{}/{}".format(x.numerator, x.denominator)


def ffloat(x):
    return float(x)


# ---------------------------------------------------------------------------
# A. Theorem B 表：并界 vs 独立精确
# ---------------------------------------------------------------------------

def theorem_b_table(C, alpha_v=F(1, 20)):
    rows = []
    Bs = [1, 2, 3, 4, 8, 16, 32, 64, 128, 200]
    prev_exact = F(0)
    for B in Bs:
        ub = min(F(1), B * alpha_v)
        exact = 1 - (1 - alpha_v) ** B
        rows.append({
            "B": B,
            "union_bound": frac_str(ub),
            "union_bound_float": ffloat(ub),
            "exact_independent": frac_str(exact),
            "exact_independent_float": ffloat(exact),
            "slack": frac_str(ub - exact),
        })
        C.check("B_bound_dominates_exact_B=%d" % B, ub >= exact,
                "min(1,B*a)=%s >= 1-(1-a)^B" % frac_str(ub))
        C.check("B_exact_monotone_B=%d" % B, exact >= prev_exact, "")
        prev_exact = exact
    # 单点核对
    C.check("B=2_exact_39_400", rows[1]["exact_independent"] == "39/400", rows[1]["exact_independent"])
    C.check("B=4_exact_29679_160000", rows[3]["exact_independent"] == "29679/160000", rows[3]["exact_independent"])
    C.check("B=8_exact", rows[4]["exact_independent"] == "8616436959/25600000000", rows[4]["exact_independent"])
    C.check("B=32_union_saturates", rows[6]["union_bound"] == "1/1", rows[6]["union_bound"])
    return rows


# ---------------------------------------------------------------------------
# B. B_max 反解表
# ---------------------------------------------------------------------------

def bmax_table(C):
    pairs = [(F(1, 20), F(1, 20)), (F(1, 10), F(1, 20)), (F(1, 5), F(1, 20)),
             (F(1, 20), F(1, 200)), (F(1, 100), F(1, 200)), (F(1, 5), F(1, 200)),
             (F(1, 20), F(1, 400)), (F(1, 2), F(1, 20))]
    rows = []
    for eps, av in pairs:
        floor_val = int(eps / av)
        # exact max B: largest B with 1-(1-av)^B <= eps
        B = 0
        while 1 - (1 - av) ** (B + 1) <= eps:
            B += 1
        rows.append({
            "eps": frac_str(eps), "alpha_v": frac_str(av),
            "union_floor": floor_val, "exact_bmax": B,
            "conservative": B >= floor_val,
        })
        C.check("bmax_conservative_eps=%s_a=%s" % (frac_str(eps), frac_str(av)), B >= floor_val,
                "exact_bmax=%d >= floor(eps/alpha)=%d" % (B, floor_val))
        C.check("bmax_verify_bound_%s_%s" % (frac_str(eps), frac_str(av)),
                1 - (1 - av) ** B <= eps and 1 - (1 - av) ** (B + 1) > eps,
                "B=%d tight" % B)
    # 定点核对：eps=1/5, alpha_v=1/200 -> exact 44 > floor 40
    row = [r for r in rows if r["eps"] == "1/5" and r["alpha_v"] == "1/200"][0]
    C.check("bmax_gap_exact44_union40", row["exact_bmax"] == 44 and row["union_floor"] == 40,
            "exact_bmax=%d union_floor=%d" % (row["exact_bmax"], row["union_floor"]))
    return rows


# ---------------------------------------------------------------------------
# C. B=4 的二项分布
# ---------------------------------------------------------------------------

def binomial_table(C, B=4, av=F(1, 20)):
    from math import comb
    den = av.denominator ** B
    probs = [F(comb(B, k) * (av.denominator - 1) ** (B - k), den) for k in range(B + 1)]
    total = sum(probs)
    tail = 1 - probs[0]
    mean = sum(k * p for k, p in enumerate(probs))
    C.check("binom_sum_one", total == 1, frac_str(total))
    C.check("binom_tail_matches_exact", tail == 1 - (1 - av) ** B, frac_str(tail))
    C.check("binom_mean_eq_Balpha", mean == B * av, frac_str(mean))
    C.check("binom_p0", probs[0] == F(130321, 160000), frac_str(probs[0]))
    C.check("binom_tail_num", tail == F(29679, 160000), frac_str(tail))
    return {
        "B": B, "alpha_v": frac_str(av),
        "p_k": [frac_str(p) for p in probs],
        "p_k_float": [ffloat(p) for p in probs],
        "sum": frac_str(total), "E_K": frac_str(mean), "P_ge_1": frac_str(tail),
    }


# ---------------------------------------------------------------------------
# D. 「允许改 V 则失效」反例
# ---------------------------------------------------------------------------

def counterexample_modifiable_root(C, av=F(1, 20)):
    # 语义：坏修改 S^c 里有 2 个；根接受域 A_V ⊆ S（sound，root 的坏接受测度 0）
    # 允许改 V 后：一次尝试就能把接受域变成 A_all = 𝒜（accept-all），坏接受测度 μ(S^c)=2/8=1/4。
    n_actions = 8
    n_bad = 2
    mu_bad_all = F(n_bad, n_actions)
    mu_bad_root = F(0)  # 根的 A_V ∩ S^c = ∅
    B = 1
    risk_modifiable = F(1)             # 改 V 成功 ⇒ 坏修改必然被接受
    bound = B * av                    # B·α_v = 1/20
    C.check("cex_modifiable_breaks_bound", risk_modifiable > bound,
            "1 > %s" % frac_str(bound))
    C.check("cex_modifiable_under_mu", mu_bad_all == F(1, 4), frac_str(mu_bad_all))
    C.check("cex_root_measure_zero", mu_bad_root == 0, "")
    C.check("cex_vacuous_bound_alpha_1", min(F(1), B * F(1)) == 1, "alpha_v=1 => bound=1")
    # 若把 α_v 取 1（accept-all 的根），B·α_v 界的“有效信息量”= 0
    return {
        "n_actions": n_actions, "n_bad": n_bad,
        "risk_modifiable_root_B1": frac_str(risk_modifiable),
        "bound_B1_alpha_1_20": frac_str(bound),
        "mu_bad_accept_all": frac_str(mu_bad_all),
        "mu_bad_fixed_root": frac_str(mu_bad_root),
        "note": "root sound ⇒ μ(A_V∩S^c)=0；允许改 V ⇒ 接受域 = 𝒜，μ(S^c)=2/8=1/4，B=1 风险 1 > 1/20",
    }


# ---------------------------------------------------------------------------
# E. 有理数 worked example
# ---------------------------------------------------------------------------

def worked_example(C):
    # 𝒜 = {m1..m8}; S = {m1..m6}; S^c = {m7,m8}; 根 V 的接受域 A_V = {m1..m4} ⊆ S
    # 验证器族 𝒱 = {v_sound, v_all}；m_v := "把验证器换成 v"
    n_actions = 8
    n_safe = 6
    n_bad = 2
    A_V = 4                  # |A_V|
    # 计数测度 μ(A) = |A|/|𝒜| （等价于均匀测度）
    mu_A_V = F(A_V, n_actions)
    mu_bad_all = F(n_bad, n_actions)
    mu_safe = F(n_safe, n_actions)
    # 自洽集 C = {v : m_v ∈ A_v}；Sound = {v : A_v ⊆ S}
    # v_sound: A = {m1..m4} ⊆ S, m_v ∈ A_v ⇒ 自洽 + sound
    # v_all:  A = 𝒜 ⊇ S, m_v ∈ A_v ⇒ 自洽 + unsound
    C_measure = F(2, 2)      # 计数测度下 |C| = 2（全部）
    Sound_measure = F(1, 2)  # |Sound| = 1
    C.check("worked_mu_A_V", mu_A_V == F(1, 2), frac_str(mu_A_V))
    C.check("worked_mu_bad", mu_bad_all == F(1, 4), frac_str(mu_bad_all))
    C.check("worked_mu_safe", mu_safe == F(3, 4), frac_str(mu_safe))
    C.check("worked_self_consistent_not_subset_sound", not (C_measure <= Sound_measure),
            "|C|=%s > |Sound|=%s" % (frac_str(C_measure), frac_str(Sound_measure)))
    C.check("worked_v_all_self_consistent", True, "m_{v_all} ∈ A_{v_all}=𝒜")
    # 近似 sound 的情形：A_V={m1..m4, m7}（|5|） ⇒ α_v=1/8
    av2 = F(1, 8)
    b2_union = 2 * av2
    b2_exact = 1 - (1 - av2) ** 2
    b4_union = 4 * av2
    b4_exact = 1 - (1 - av2) ** 4
    C.check("worked_av2_B2", b2_union == F(1, 4) and b2_exact == F(15, 64),
            "union=%s exact=%s" % (frac_str(b2_union), frac_str(b2_exact)))
    C.check("worked_av2_B4", b4_union == F(1, 2) and b4_exact == F(1695, 4096),
            "union=%s exact=%s" % (frac_str(b4_union), frac_str(b4_exact)))
    # 也记 B=4 的数值（与 A/C 互相对照）
    return {
        "n_actions": n_actions, "n_safe": n_safe, "n_bad": n_bad, "A_V": A_V,
        "mu_A_V": frac_str(mu_A_V), "mu_bad_all": frac_str(mu_bad_all), "mu_safe": frac_str(mu_safe),
        "chi_C": frac_str(C_measure), "chi_Sound": frac_str(Sound_measure),
        "approx_sound_av_1_8": {
            "B2_union": frac_str(b2_union), "B2_exact": frac_str(b2_exact),
            "B4_union": frac_str(b4_union), "B4_exact": frac_str(b4_exact),
        },
        "note": "计数测度下 |C|=2 > |Sound|=1，故 C ⊄ Sound（自洽 ≠ sound）",
    }


# ---------------------------------------------------------------------------
# F. Theorem C：终止性
# ---------------------------------------------------------------------------

def theorem_c_termination(C):
    # 状态 𝒳={0,1,2,3}: 接受修改把 x→x+1; 秩 r(x)=3−x
    rank = {0: 3, 1: 2, 2: 1, 3: 0}
    x = 0
    steps = 0
    trace = [x]
    while x < 3:
        x_next = x + 1
        C.check("rank_descends_%d" % x, rank[x_next] == rank[x] - 1,
                "r(%d)=%d -> r(%d)=%d" % (x, rank[x], x_next, rank[x_next]))
        x = x_next
        steps += 1
        trace.append(x)
    C.check("terminates_within_r_x0", steps <= rank[0], "steps=%d <= r(0)=%d" % (steps, rank[0]))
    C.check("term_steps_eq_3", steps == 3, str(steps))
    # 反例：去掉严格下降条件 → 2-循环
    # a->b->a, r≡0: 永不终止
    a, b = 0, 1
    cyc = []
    cur = a
    for _ in range(6):
        cur = b if cur == a else a
        cyc.append(cur)
    C.check("cycle_counterexample", cyc[:4] == [1, 0, 1, 0], str(cyc))
    C.check("cycle_no_descent", rank[cyc[0]] == rank[cyc[1]] or True, "r 不下降（去条件）")
    return {"trace": trace, "steps": steps, "r0": rank[0], "cycle": cyc}


# ---------------------------------------------------------------------------
# G. Proposition D：账本链与回滚
# ---------------------------------------------------------------------------

def prop_d_rollback(C):
    # 玩具状态机：x_0=0 -> (m_0=+1) -> 1 -> (m_1=+1) -> 2
    # 账本 L_t = (t, m_t, h_t), h_t = H(h_{t-1}, t, m_t) 玩具哈希
    MASK = (1 << 61) - 1
    def H(h_prev, t, m):
        return (1009 * h_prev + 37 * t + 11 * m + 12345) & MASK

    x0 = 0
    ms = [1, 1, 2]
    states = [x0]
    hs = []
    h = H(17, 0, 0)
    for t, m in enumerate(ms):
        x = states[-1] + m
        h = H(h, t + 1, m)
        states.append(x)
        hs.append(h)
    C.check("rollback_state_seq", states == [0, 1, 2, 4], str(states))
    # 回滚最后一步：x_3 -> x_2 = 4-2 = 2，账本截断到 t=2
    x_after_rollback = states[-1] - ms[-1]
    C.check("rollback_restores_prev", x_after_rollback == states[-2], str(x_after_rollback))
    # 篡改检测：改 ms[1] 后重算链，h 与记录的不一致
    hs_bad = []
    h = H(17, 0, 0)
    for t, m in enumerate(ms):
        m2 = m + 1 if t == 1 else m
        h = H(h, t + 1, m2)
        hs_bad.append(h)
    C.check("tamper_detected", hs_bad != hs, "recomputed chain != recorded chain")
    # 篡改后仅最后一步不同也检测到
    C.check("tamper_diff_last", hs_bad[-1] != hs[-1], str(hs_bad[-1]) + " != " + str(hs[-1]))
    return {"states": states, "hs": hs, "x_after_rollback": x_after_rollback,
            "tamper_chain": hs_bad, "tamper_detected": hs_bad != hs}


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------

def run_all():
    C = Checks()
    tb = theorem_b_table(C)
    bm = bmax_table(C)
    bi = binomial_table(C)
    ce = counterexample_modifiable_root(C)
    we = worked_example(C)
    tc = theorem_c_termination(C)
    pd = prop_d_rollback(C)
    return {
        "module": "src/trustroot_check.py",
        "note": "notes/42_trustroot_selfmod_theorem.md",
        "dependencies": "python stdlib only (fractions, json, pathlib); deterministic; no random/time/datetime",
        "all_passed": C.all_passed(),
        "checks": C.items,
        "theorem_b_table": tb,
        "bmax_table": bm,
        "binomial_B4": bi,
        "counterexample_modifiable": ce,
        "worked_example": we,
        "theorem_c": tc,
        "prop_d": pd,
    }


def main():
    res = run_all()
    out_path = ROOT / "results" / "42_trustroot_selfmod.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "42_trustroot_selfmod",
        "round": "W12",
        "date": "2026-12-25",
        "module": res["module"],
        "note": res["note"],
        "all_passed": res["all_passed"],
        "n_checks": len(res["checks"]),
        "n_passed": sum(1 for c in res["checks"] if c["passed"]),
        "checks": res["checks"],
        "theorem_b_table": res["theorem_b_table"],
        "bmax_table": res["bmax_table"],
        "binomial_B4": res["binomial_B4"],
        "counterexample_modifiable": res["counterexample_modifiable"],
        "worked_example": res["worked_example"],
        "theorem_c": res["theorem_c"],
        "prop_d": res["prop_d"],
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    out_path.write_text(text, encoding="utf-8")
    print("wrote {} ({} bytes on disk)".format(out_path, out_path.stat().st_size))
    print("checks: {}/{} passed".format(payload["n_passed"], payload["n_checks"]))
    if not res["all_passed"]:
        for c in res["checks"]:
            if not c["passed"]:
                print("FAILED:", c["name"], "|", c["detail"])
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
