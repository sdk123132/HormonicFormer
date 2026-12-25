# -*- coding: utf-8 -*-
"""notes/09 机检（V2 修订）：真实正迁移 M(N,n,gamma,p) 的精确、确定性、纯 stdlib 计算。

模型（与 notes/09_positive_actual_delta.md 一致）：
  H = {h_1,...,h_N} (N>=2)；真假设 h* = h_1；0-1 识别损失 R_t(a)=1{a != h*}.
  通道（T1 精确）：D_t=(Z_1..Z_n) iid, P(Z=h*|h*)=gamma, P(Z=j|h*)=q:=(1-gamma)/(N-1).
  可辨识（T3 弱化读法）：gamma>1/N  <=>  r := gamma/q = gamma(N-1)/(1-gamma) > 1.
  先验 pi_E(h*)=p, pi_E(j)=(1-p)/(N-1) (j>=2); A := p(N-1)/(1-p); t := floor(log_r A); eq := (A == r^t).
  rho_0: 均匀先验 MAP; rho_E: pi_E MAP. 平局：默认在全体后验最大者间均匀随机（两臂共用）.
  记号：k_h:=#{i:Z_i=h}, M:=max_{j>=2} k_j, d:=M-k_1, T:=#{j>=2: k_j=M},
        Q_0:=E[1{d=0} T/(1+T)], E_t:=E[1{d=t} T/(1+T)],
        Delta(p):=E[R_t(rho_0)]-E[R_t(rho_E)] = P(1<=d<=t)+Q_0-1{A=r^t}E_t  (for 0<p<1).
  JSON 中 p 存在键 "rho"/"rho_at_threshold" 下（见 meta.symbol_note）.
  Et_true = E_t；Et_correction = 1{A=r^t} E_t（= delta 闭式里实际减去的项）.

运行（在 cross_world_rsi 目录）：
    python src/positive_delta_check.py          # 重新生成 results/09_positive_actual_delta.json
    python -m pytest -q                         # 运行 tests/test_positive_delta_check.py
本模块只依赖标准库；所有概率/期望/分数值用 fractions.Fraction 精确计算；无随机/时间/网络。
"""

from fractions import Fraction as F
from itertools import product
from math import factorial, log
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
RESULT_PATH = ROOT / "results" / "09_positive_actual_delta.json"


# ---------------------------------------------------------------------------
# 1. 组合与精确基础工具
# ---------------------------------------------------------------------------
def compositions(n, k):
    """按确定顺序产出全部 k 元非负整数向量（和为 n）。"""
    if k == 1:
        yield (n,)
        return
    for c in range(n + 1):
        for rest in compositions(n - c, k - 1):
            yield (c,) + rest


def multinomial_prob(counts, probs):
    """多项分布概率（Fraction 精确）。"""
    n = sum(counts)
    num = factorial(n)
    for c in counts:
        num //= factorial(c)
    p = F(num)
    for c, q in zip(counts, probs):
        p *= q ** c
    return p


def floor_log_power(r, A):
    """精确计算 t = floor(log_r A) 与 eq = (A == r^t)，r>1, A>0 为 Fraction。"""
    if A == 1:
        return 0, True
    t = 0
    if A > 1:
        x = F(1)
        while x * r <= A:
            x *= r
            t += 1
        return t, (x == A)
    x = F(1)
    while x > A:
        x /= r
        t -= 1
    return t, (x == A)


def channel_params(N, gamma):
    gamma = F(gamma)
    q = (1 - gamma) / (N - 1)
    r = gamma / q
    return q, r


def prior_odds(p, N):
    p = F(p)
    if 0 < p < 1:
        return p * (N - 1) / (1 - p)
    if p == 0:
        return F(0)
    return None  # p == 1


# ---------------------------------------------------------------------------
# 2. 主计算：Delta(p) 的精确值 + Lemma 09-2 闭式交叉断言
# ---------------------------------------------------------------------------
def analyze(n, N, gamma, p):
    """精确计算 M(N,n,gamma,p) 下 truth=h_1 的 (P_0, P_E, Delta, Q_0, E_t, ...)。

    同时用 Lemma 09-2 的闭式做内部断言：
        P_0 = P(d<=0) - Q_0 ;  P_E = P(d<=t) - 1{A=r^t} E_t ;  Delta = P(1<=d<=t)+Q_0-1{A=r^t}E_t.
    """
    gamma = F(gamma)
    p = F(p)
    q, r = channel_params(N, gamma)
    A = prior_odds(p, N)
    if 0 < p < 1:
        t, eq = floor_log_power(r, A)
    else:
        t, eq = None, False

    probs = [gamma] + [q] * (N - 1)
    P0 = F(0)
    PE = F(0)
    Q0 = F(0)
    Et_true = F(0)
    pd = {}

    for counts in compositions(n, N):
        pr = multinomial_prob(counts, probs)
        a = counts[0]
        others = counts[1:]
        M = max(others)
        T = sum(1 for c in others if c == M)
        d = M - a
        pd[d] = pd.get(d, F(0)) + pr

        # (i) uniform-prior MAP: correct prob 1 (d<0), 1/(1+T) (d=0), 0 (d>0)
        if d < 0:
            P0 += pr
        elif d == 0:
            P0 += pr / (1 + T)

        # (ii) pi_E MAP via exact weight comparisons w_1/w_j = A r^{a - k_j}
        if p == 1:
            PE += pr
        elif p == 0:
            pass
        else:
            gt = 0
            ti = 0
            for c in others:
                v = A * r ** (a - c)
                if v > 1:
                    gt += 1
                elif v == 1:
                    ti += 1
            if gt == len(others):
                PE += pr
            elif gt + ti == len(others):
                PE += pr / (1 + ti)

        if d == 0:
            Q0 += pr * T / (1 + T)
        if t is not None and d == t:
            Et_true += pr * T / (1 + T)

    Pd_le_0 = sum((v for dd, v in pd.items() if dd <= 0), F(0))
    P0_cf = Pd_le_0 - Q0
    assert P0 == P0_cf, (n, N, gamma, p, P0, P0_cf)

    if t is not None:
        Pd_le_t = sum((v for dd, v in pd.items() if dd <= t), F(0))
        PE_cf = Pd_le_t - (Et_true if eq else F(0))
        assert PE == PE_cf, (n, N, gamma, p, PE, PE_cf)
        Pd_1_to_t = sum((v for dd, v in pd.items() if 1 <= dd <= t), F(0))
        Pd_1_to_tm1 = sum((v for dd, v in pd.items() if 1 <= dd <= t - 1), F(0))
        Et_corr = Et_true if eq else F(0)
        # general identity (valid for all t, incl. t<0): Delta = [P(d<=t)-P(d<=0)] + Q0 - eq*Et_true
        assert PE - P0 == (Pd_le_t - Pd_le_0) + Q0 - Et_corr, (n, N, gamma, p)
        if t >= 0:
            assert PE - P0 == Pd_1_to_t + Q0 - Et_corr, (n, N, gamma, p)
    else:
        Pd_le_t = None
        Pd_1_to_t = None
        Pd_1_to_tm1 = None
        Et_corr = None

    return dict(
        n=n, N=N, gamma=gamma, rho=p, r=r, A=A, t=t, eq=eq,
        P0=P0, PE=PE, risk0=1 - P0, riskE=1 - PE, delta=PE - P0,
        Q0=Q0,
        Et_true=(Et_true if t is not None else None),
        Et_correction=Et_corr,
        Pd_le_0=Pd_le_0, Pd_le_t=Pd_le_t, Pd_1_to_t=Pd_1_to_t, Pd_1_to_tm1=Pd_1_to_tm1,
        Pd_d_eq_0=pd.get(0, F(0)),
        Pd_d_eq_t=(sum((v for dd, v in pd.items() if dd == t), F(0)) if t is not None else None),
        Pd_t1_to_m1=sum((v for dd, v in pd.items() if t is not None and t + 1 <= dd <= -1), F(0)),
        Pd_ge_1=sum((v for dd, v in pd.items() if dd >= 1), F(0)),
    )


# ---------------------------------------------------------------------------
# 3. 独立实现（用于交叉验证；不经过闭式）
# ---------------------------------------------------------------------------
def receiver_stats(n, N, gamma, p, truth=0, tie="random"):
    """按计数枚举，逐 D 计算两接收器的正确概率（通用 truth；tie=random 或 deterministic 最小下标）。"""
    gamma = F(gamma)
    p = F(p)
    q = (1 - gamma) / (N - 1)
    r = gamma / q
    probs = [q] * N
    probs[truth] = gamma
    pri = [(1 - p) / (N - 1)] * N
    pri[0] = p
    P0 = F(0)
    PE = F(0)
    for counts in compositions(n, N):
        pr = multinomial_prob(counts, probs)
        mx = max(counts)
        if tie == "random":
            ties = sum(1 for c in counts if c == mx)
            if counts[truth] == mx:
                P0 += pr / ties
        else:
            if counts.index(mx) == truth:
                P0 += pr
        w = [pri[h] * r ** counts[h] for h in range(N)]
        mw = max(w)
        if tie == "random":
            ties = sum(1 for x in w if x == mw)
            if w[truth] == mw:
                PE += pr / ties
        else:
            if w.index(mw) == truth:
                PE += pr
    return P0, PE


def sequence_stats(n, N, gamma, p, truth=0):
    """与计数枚举独立的第二实现：遍历 H^n 的全部序列（itertools.product）。"""
    gamma = F(gamma)
    p = F(p)
    q = (1 - gamma) / (N - 1)
    r = gamma / q
    pri = [(1 - p) / (N - 1)] * N
    pri[0] = p
    P0 = F(0)
    PE = F(0)
    for seq in product(range(N), repeat=n):
        pr = F(1)
        for z in seq:
            pr *= gamma if z == truth else q
        counts = [0] * N
        for z in seq:
            counts[z] += 1
        mx = max(counts)
        ties = sum(1 for c in counts if c == mx)
        if counts[truth] == mx:
            P0 += pr / ties
        w = [pri[h] * r ** counts[h] for h in range(N)]
        mw = max(w)
        ties = sum(1 for x in w if x == mw)
        if w[truth] == mw:
            PE += pr / ties
    return P0, PE


def deterministic_tie_average_risk(n, N, gamma):
    """确定性最小下标平局规则 g(D)=argmax_h k_h（最小下标）在 h*~Unif(H) 下的平均风险。

    用于 Prop 09-3(a) 的等号条件：任何在 P_mix-a.e. D 上取到后验最大者的规则都取等号。
    """
    gamma = F(gamma)
    q = (1 - gamma) / (N - 1)
    risks = []
    for truth in range(N):
        probs = [q] * N
        probs[truth] = gamma
        risk = F(0)
        for counts in compositions(n, N):
            pr = multinomial_prob(counts, probs)
            if counts.index(max(counts)) != truth:
                risk += pr
        risks.append(risk)
    return sum(risks) / N, risks


def minimax_bruteforce(N, n, gamma):
    """穷举全部确定性接收器 g: H^n -> H，验证 min_g avg_{h*} R(g) == 1 - P_0。"""
    gamma = F(gamma)
    q = (1 - gamma) / (N - 1)
    seqs = list(product(range(N), repeat=n))
    P = [[None] * len(seqs) for _ in range(N)]
    for si, s in enumerate(seqs):
        for i in range(N):
            pr = F(1)
            for z in s:
                pr *= gamma if z == i else q
            P[i][si] = pr
    bayes_correct = sum(max(P[i][si] for i in range(N)) for si in range(len(seqs))) / N
    n_receivers = N ** len(seqs)
    min_avg_risk = None
    if n_receivers <= 200000:
        for g in product(range(N), repeat=len(seqs)):
            ar = sum(sum(P[i][si] for i in range(N) if i != g[si]) for si in range(len(seqs))) / N
            if min_avg_risk is None or ar < min_avg_risk:
                min_avg_risk = ar
    return bayes_correct, min_avg_risk, n_receivers


# ---------------------------------------------------------------------------
# 4. JSON 辅助
# ---------------------------------------------------------------------------
def jd(x):
    if isinstance(x, F):
        return {"exact": str(x), "approx": round(float(x), 8)}
    return x


def clean(d):
    return {k: (jd(v) if isinstance(v, F) else v) for k, v in d.items()}


def conv(o):
    if isinstance(o, F):
        return {"exact": str(o), "approx": round(float(o), 10)}
    if isinstance(o, dict):
        return {k: conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [conv(v) for v in o]
    return o


def kl_piE_pi0(N, p):
    """S(pi_E) = KL(pi_E || pi_0)（nats, float 近似，仅展示）。"""
    p = float(p)
    if p <= 0.0 or p >= 1.0:
        return None
    return p * log(N * p) + (1.0 - p) * log(N * (1.0 - p) / (N - 1))


# ---------------------------------------------------------------------------
# 5. 全部检查与表格
# ---------------------------------------------------------------------------
GAMMAS = (F(1, 5), F(1, 3), F(1, 2), F(3, 5), F(3, 4))
PS = (F(1, 20), F(1, 4), F(1, 3), F(1, 2), F(3, 5), F(3, 4), F(4, 5), F(19, 20))


def grid_crosscheck():
    """交叉检查 1：枚举 vs 闭式（P0, PE）+ 均匀接收器风险对真假设的不变性。"""
    cnt = 0
    for N in (2, 3, 4):
        for gamma in GAMMAS:
            if not (gamma > F(1, N) and gamma < 1):
                continue
            for p in PS:
                for n in range(0, 6 if N <= 3 else 4):
                    a = analyze(n, N, gamma, p)
                    P0e, PEe = receiver_stats(n, N, gamma, p, truth=0)
                    assert a["P0"] == P0e and a["PE"] == PEe, (N, gamma, p, n)
                    if n <= 3:
                        P0t, _ = receiver_stats(n, N, gamma, p, truth=min(1, N - 1))
                        assert P0t == P0e, (N, gamma, p, n)
                    cnt += 1
    return cnt


def identity_sign_checks():
    """交叉检查 2：闭式恒等式 + 符号三分（p<1/N <=0；=1/N 0；带内 =Q0；p>=gamma >=0 且通常 >0）。"""
    cnt_id = 0
    cnt_sign = 0
    fails = []
    for N in (2, 3, 4):
        for gamma in GAMMAS:
            if not (gamma > F(1, N) and gamma < 1):
                continue
            for p in (F(0),) + PS + (F(1),):
                for n in range(0, 6 if N <= 3 else 4):
                    a = analyze(n, N, gamma, p)
                    d = a["delta"]
                    # identity (holds by construction in analyze; re-derive explicitly)
                    if p == 0:
                        rhs = -a["P0"]
                    elif p == 1:
                        rhs = 1 - a["P0"]
                    else:
                        rhs = (a["Pd_le_t"] - a["Pd_le_0"]) + a["Q0"] - a["Et_correction"]
                    assert d == rhs, (N, gamma, p, n)
                    cnt_id += 1
                    # sign trichotomy
                    if p < F(1, N):
                        ok = (d <= 0)
                    elif p == F(1, N):
                        ok = (d == 0)
                    elif p < gamma:
                        ok = (d >= 0) and (d == a["Q0"])  # band: exactly tie term
                    else:
                        ok = (d >= 0) and (a["Pd_1_to_t"] == 0 or d > 0)
                    if ok:
                        cnt_sign += 1
                    else:
                        fails.append((str(N), str(gamma), str(p), n, str(d)))
    return cnt_id, cnt_sign, fails


def sequence_bruteforce_checks():
    """交叉检查 3：序列级暴力枚举（独立实现）vs 计数枚举。"""
    cases = [
        (2, 3, F(3, 4), F(4, 5), 0),
        (2, 3, F(3, 4), F(4, 5), 1),
        (3, 2, F(1, 2), F(3, 5), 0),
        (3, 2, F(1, 2), F(3, 5), 2),
        (3, 3, F(1, 2), F(0), 0),
        (3, 3, F(1, 2), F(1), 1),
        (3, 1, F(1, 2), F(1, 4), 0),
        (2, 4, F(2, 3), F(1, 2), 0),
        (3, 3, F(2, 3), F(3, 4), 2),
    ]
    for N, n, gamma, p, truth in cases:
        P0c, PEc = receiver_stats(n, N, gamma, p, truth=truth)
        P0s, PEs = sequence_stats(n, N, gamma, p, truth=truth)
        assert P0c == P0s and PEc == PEs, (N, n, gamma, p, truth)
    return len(cases)


def threshold_equivalence_checks():
    """交叉检查 4：p>=gamma <=> t>=1；p>=p_k <=> t>=k；p_k = r^k/(N-1+r^k)。"""
    cnt = 0
    for N in (2, 3, 4, 5):
        for gamma in (F(1, 2), F(3, 5), F(3, 4), F(9, 10)):
            if not (gamma > F(1, N) and gamma < 1):
                continue
            q, r = channel_params(N, gamma)
            for k in (1, 2, 3):
                pk = r ** k / (N - 1 + r ** k)
                if k == 1:
                    assert pk == gamma, (N, gamma, pk)
                for eps in (F(-1, 1000), F(0), F(1, 1000)):
                    p = pk + eps
                    if not (0 < p < 1):
                        continue
                    A = prior_odds(p, N)
                    t, _ = floor_log_power(r, A)
                    assert (t >= k) == (p >= pk), (N, gamma, k, p, t)
                    cnt += 1
    return cnt


def boundary_checks():
    """F1（p<1/N 的精确刻画）、F5（等号条件例）、F6（gamma->1）的精确机检。"""
    # --- F1: zero-delta boundary examples (p<1/N, delta=0) ---
    zero_examples = [
        (3, 1, F(1, 2), F(1, 4)),
        (2, 3, F(3, 4), F(2, 5)),
        (2, 3, F(9, 10), F(1, 4)),
        (3, 1, F(3, 4), F(1, 10)),
    ]
    zero_rows = []
    for N, n, gamma, p in zero_examples:
        a = analyze(n, N, gamma, p)
        assert a["delta"] == 0, (N, n, gamma, p, a["delta"])
        zero_rows.append(clean(a) | {"case": "delta_zero"})
    # --- F1: strict-negative examples ---
    neg_examples = [
        (2, 1, F(3, 4), F(1, 4)),    # t=-1, A=1/r exactly (eq=True) -> -3/8
        (2, 1, F(3, 4), F(1, 10)),   # t=-2 -> -3/4
        (3, 2, F(1, 2), F(1, 4)),    # N>=3,n>=2, t=-1, A!=1/r -> -1/4 (P(d=0)=1/2)
        (2, 2, F(3, 4), F(1, 4)),    # N=2 even n, t=-1, eq -> -3/16
        (3, 1, F(1, 2), F(1, 10)),   # n=1, t=-3 -> -1/2
    ]
    neg_rows = []
    for N, n, gamma, p in neg_examples:
        a = analyze(n, N, gamma, p)
        assert a["delta"] < 0, (N, n, gamma, p, a["delta"])
        neg_rows.append(clean(a) | {"case": "delta_negative"})
    # exact characterization over grid: delta<0 iff Pd_d_eq_0>0 or Pd_t1_to_m1>0 or (eq and Et_true>0)
    char_cnt = 0
    for N in (2, 3, 4):
        for gamma in GAMMAS:
            if not (gamma > F(1, N) and gamma < 1):
                continue
            for p in (F(0), F(1, 20), F(1, 10), F(1, 4), F(1, 3) - F(1, 20), F(1, 3) - F(1, 100)):
                if not (p < F(1, N)):
                    continue
                for n in range(0, 6 if N <= 3 else 4):
                    a = analyze(n, N, gamma, p)
                    if p == 0:
                        cond = True  # P(d=0)... for p=0 delta=-P0<0 always (P0>0)
                    else:
                        cond = (a["Pd_d_eq_0"] > 0) or (a["Pd_t1_to_m1"] > 0) or (a["eq"] and a["Et_true"] > 0)
                    assert (a["delta"] < 0) == cond, (N, gamma, p, n, a["delta"], cond)
                    if p > 0:
                        char_cnt += 1
    # N>=3 & n>=2 => strictly negative for all p<1/N
    for N in (3, 4):
        for gamma in (F(1, 2), F(3, 4)):
            for p in (F(1, 20), F(1, 4), F(1, 3) - F(1, 100)):
                if not (p < F(1, N)):
                    continue
                for n in range(2, 6):
                    assert analyze(n, N, gamma, p)["delta"] < 0
    # N=2 even n>=2 => strictly negative; N=2 odd n: delta=0 iff t=-1 and A != 1/r, else <0
    for gamma in (F(3, 4), F(9, 10)):
        for n_even in (2, 4, 6):
            for p in (F(1, 20), F(1, 4)):
                a = analyze(n_even, 2, gamma, p)
                assert a["Pd_d_eq_0"] > 0 and a["delta"] < 0
        for n_odd in (1, 3, 5):
            for p in (F(1, 10), F(1, 4), F(2, 5)):
                if not (p < F(1, 2)):
                    continue
                a = analyze(n_odd, 2, gamma, p)
                assert a["Pd_d_eq_0"] == 0
                if a["t"] == -1 and not a["eq"]:
                    assert a["delta"] == 0, (gamma, n_odd, p, a["delta"])
                else:
                    assert a["delta"] < 0, (gamma, n_odd, p, a["delta"])
    # --- F5: deterministic smallest-index tie receiver attains 1 - P_0 on average ---
    f5_rows = []
    for N, n, gamma in ((3, 3, F(1, 2)), (3, 2, F(1, 2)), (2, 3, F(3, 4)), (3, 1, F(1, 2))):
        avg, risks = deterministic_tie_average_risk(n, N, gamma)
        base = analyze(n, N, gamma, F(1, N))["risk0"]
        assert avg == base, (N, n, gamma, avg, base)
        f5_rows.append(dict(N=N, n=n, gamma=jd(gamma), per_truth_risks=[jd(x) for x in risks],
                            avg_risk=jd(avg), baseline_1_minus_P0=jd(base), equal=(avg == base),
                            case="deterministic smallest-index tie (Prop 09-3(a) equality)"))
    # --- F6: gamma->1 with p<1/N gives t=-1 and delta -> 0 from below ---
    a6 = analyze(2, 3, F(9999, 10000), F(1, 10))
    assert a6["t"] == -1 and a6["eq"] is False and a6["delta"] == F(-9999, 100000000)
    f6_row = clean(a6) | {"case": "gamma->1, p<1/N: t=-1, delta=-9999/1e8"}
    return dict(f1_zero_delta_examples=zero_rows, f1_negative_examples=neg_rows,
                f1_characterization_checks=char_cnt, f5_equality_rows=f5_rows,
                f6_gamma_to_1=f6_row)


def main_tables():
    main = []
    for n in range(0, 9):
        main.append(clean(analyze(n, 2, F(3, 4), F(4, 5))))

    detail = []
    for counts in compositions(3, 2):
        pr = multinomial_prob(counts, [F(3, 4), F(1, 4)])
        a, b = counts[0], counts[1]
        d = b - a
        c0 = 1 if d < 0 else (F(1, 2) if d == 0 else 0)
        v = F(4) * F(3) ** (a - b)
        cE = 1 if v > 1 else (F(1, 2) if v == 1 else 0)
        detail.append(dict(counts=list(counts), prob=jd(pr), d=d,
                           w_uniform_correct=jd(c0), w_priorE_correct=jd(cE)))

    sweep = []
    for p in (F(0), F(1, 10), F(1, 4), F(1, 3), F(9, 20), F(1, 2), F(3, 5), F(2, 3), F(4, 5), F(9, 10)):
        dd = clean(analyze(3, 3, F(1, 2), p))
        dd["S_KL_piE_pi0_approx"] = kl_piE_pi0(3, p)
        sweep.append(dd)

    gapA = clean(analyze(1, 10, F(3, 4), F(1, 2)))
    gapA["S_KL_piE_pi0_approx"] = kl_piE_pi0(10, F(1, 2))
    gapB = clean(analyze(2, 10, F(3, 4), F(1, 2)))
    gapB["S_KL_piE_pi0_approx"] = kl_piE_pi0(10, F(1, 2))

    det = []
    for p in (F(0), F(1, 10), F(1, 4), F(1, 3), F(9, 20), F(1, 2), F(3, 5), F(2, 3), F(4, 5), F(9, 10)):
        a = analyze(3, 3, F(1, 2), p)
        if p == 0:
            delta_det = -a["Pd_le_0"]
        elif p == 1:
            delta_det = 1 - a["Pd_le_0"]
        else:
            delta_det = a["Pd_le_t"] - a["Pd_le_0"]
        det.append(dict(rho=jd(p), A=jd(a["A"]), t=a["t"], delta_det=jd(delta_det),
                        Pd_le_0=jd(a["Pd_le_0"]), Pd_le_t=jd(a["Pd_le_t"])))

    avg = []
    for (n, gamma) in ((1, F(1, 2)), (3, F(1, 2)), (2, F(3, 4))):
        N = 3
        for p in (F(1, 3), F(3, 5), F(4, 5)):
            base = analyze(n, N, gamma, p)["risk0"]
            risks = []
            for truth in range(N):
                P0t, PEt = receiver_stats(n, N, gamma, p, truth=truth)
                assert P0t == 1 - base
                risks.append(1 - PEt)
            avg_risk = sum(risks) / N
            avg.append(dict(n=n, N=N, gamma=jd(gamma), rho=jd(p), baseline_risk=jd(base),
                            piE_receiver_risks=[jd(x) for x in risks], avg_risk_piE=jd(avg_risk),
                            avg_delta=jd(base - avg_risk), avg_delta_nonpos=(avg_risk >= base)))

    mm = []
    for N, n, g in ((3, 1, F(1, 2)), (2, 3, F(3, 4)), (3, 2, F(1, 2))):
        bc, mar, nr = minimax_bruteforce(N, n, g)
        P0, _ = receiver_stats(n, N, g, F(1, 3), truth=0)
        assert bc == P0 and mar == 1 - bc, (N, n, bc, P0, mar)
        mm.append(dict(N=N, n=n, gamma=jd(g), n_deterministic_receivers=nr,
                       bayes_correct=jd(bc), uniform_MAP_P0=jd(P0), eq=(bc == P0),
                       brute_force_min_avg_risk=jd(mar), eq_min_avg_risk=(mar == 1 - bc),
                       minimax_value=jd(1 - bc), uniform_MAP_risk=jd(1 - bc)))

    thr = []
    for gamma, N, n in ((F(3, 4), 2, 3), (F(1, 2), 3, 3), (F(1, 2), 3, 1), (F(3, 4), 2, 2), (F(1, 2), 3, 2)):
        row = {"N": N, "n": n, "gamma": jd(gamma), "rho_at_threshold": jd(gamma)}
        for tag, p in (("below_gamma", gamma - F(1, 100)), ("at_gamma", gamma), ("above_gamma", gamma + F(1, 100))):
            a = analyze(n, N, gamma, p)
            row[tag] = {"rho": jd(p), "A": jd(a["A"]), "t": a["t"], "eq": a["eq"],
                        "delta": jd(a["delta"]), "P1_t": jd(a["Pd_1_to_t"])}
        thr.append(row)

    band = [dict(n=n, delta_exact=str(analyze(n, 3, F(1, 2), F(2, 5))["delta"]),
                 delta_approx=round(float(analyze(n, 3, F(1, 2), F(2, 5))["delta"]), 8))
            for n in range(0, 9)]
    nonmono = [dict(n=n, delta_exact=str(analyze(n, 3, F(2, 5), F(9, 20))["delta"]),
                    delta_approx=round(float(analyze(n, 3, F(2, 5), F(9, 20))["delta"]), 8))
               for n in range(5, 10)]

    et_checks = []
    for N, n, gamma, p, expect in (
        (2, 1, F(3, 4), F(4, 5), F(1, 8)),
        (2, 3, F(3, 4), F(4, 5), F(9, 128)),
        (3, 3, F(1, 2), F(1, 10), F(1, 12)),
        (3, 3, F(1, 2), F(1, 4), F(3, 16)),
        (3, 3, F(1, 2), F(9, 20), F(1, 8)),
        (3, 3, F(1, 2), F(3, 5), F(3, 32)),
    ):
        a = analyze(n, N, gamma, p)
        assert a["Et_true"] == expect, (N, n, gamma, p, a["Et_true"], expect)
        et_checks.append(dict(N=N, n=n, gamma=jd(gamma), rho=jd(p), t=a["t"], eq=a["eq"],
                              Et_true=jd(a["Et_true"]), Et_correction=jd(a["Et_correction"])))

    return dict(main=main, detail=detail, sweep=sweep, gapA=gapA, gapB=gapB, det=det,
                avg=avg, mm=mm, thr=thr, band=band, nonmono=nonmono, et_checks=et_checks)


def build_results():
    """运行全部检查并返回可 JSON 序列化的结果字典。"""
    n_grid = grid_crosscheck()
    n_id, n_sign, sign_fails = identity_sign_checks()
    n_seq = sequence_bruteforce_checks()
    n_thr = threshold_equivalence_checks()
    bnd = boundary_checks()
    T = main_tables()

    payload = {
        "meta": {
            "note": "notes/09_positive_actual_delta.md",
            "module": "src/positive_delta_check.py",
            "tests": "tests/test_positive_delta_check.py",
            "role": "W1 (round 2, V2-revised) - actual positive transfer in noisy identification model",
            "arithmetic": "fractions.Fraction exact; deterministic histogram + sequence enumeration; log only for displayed KL (float, approx)",
            "dependencies": "python stdlib only (fractions, itertools, math, json, pathlib)",
            "deterministic": True,
            "how_to_run": "python src/positive_delta_check.py ; python -m pytest -q",
            "tie_break": "uniform random among MAP maximizers (both receivers share it); deterministic variant reported separately",
            "model_summary": "H size N; truth h*=h_1; n iid samples; P(Z=h*|h*)=gamma, P(Z=j|h*)=q=(1-gamma)/(N-1); r=gamma/q=gamma(N-1)/(1-gamma); pi_E(h*)=p, pi_E(j)=(1-p)/(N-1); A=p(N-1)/(1-p); t=floor(log_r A); eq=(A==r^t); d=max_{j>=2}k_j-k_1; T=#{j>=2:k_j=M}; Q0=E[1{d=0}T/(1+T)]; Et_true=E[1{d=t}T/(1+T)]; Et_correction=1{A=r^t}Et_true",
            "symbol_note": "alignment mass pi_E(h*) is stored under key 'rho' (and 'rho_at_threshold'); in notes/09_positive_actual_delta.md it is written p. Receiver is rho (BRIEF). delta = E[R(rho_0)] - E[R(rho_E)] (positive = transfer gain).",
            "et_note": "Et_true = E[1{d=t} T/(1+T)] for t=floor(log_r A) (defined when 0<p<1; None for p=0,1). Et_correction = 1{A=r^t}*Et_true = the term actually subtracted in the general identity Delta = [P(d<=t)-P(d<=0)] + Q_0 - Et_correction (Lemma 09-2; for t>=0 this is P(1<=d<=t)+Q_0-Et_correction). V1 JSON's field 'Et' stored Et_correction only; V2 JSON stores both fields.",
            "v2_fixes": "F1 (p<1/N boundary characterization: delta<0 iff P(d=0)>0 or P(t+1<=d<=-1)>0 or (eq and E_t>0)); F5 (Prop 09-3(a) equality condition); F6 (gamma->1: t in {0,-1}); F8 (Et field naming).",
        },
        "checks": {
            "all_asserts_passed": True,
            "enumeration_vs_closed_form_grid_checks": n_grid,
            "identity_enumeration_checks": n_id,
            "sign_trichotomy_checks_ok": n_sign,
            "sign_trichotomy_fail": sign_fails,
            "sequence_bruteforce_checks": n_seq,
            "threshold_equivalence_checks": n_thr,
            "f1_characterization_checks": bnd["f1_characterization_checks"],
            "closed_form": "P0 = P(d<=0) - Q0 ; PE = P(d<=t) - eq*Et_true ; delta = [P(d<=t)-P(d<=0)] + Q0 - eq*Et_true  (for t>=0: = P(1<=d<=t)+Q0-eq*Et_true)",
            "minimax_check": "uniform-MAP (symmetric tie) risk == 1-P0 for every truth; brute-force min over all deterministic receivers of uniform-average risk == 1-P0; Bayes correct == P0",
        },
        "table_main_N2_gamma3_4_rho4_5": T["main"],
        "table_main_detail_n3": T["detail"],
        "table_degradation_N3_gamma1_2_n3": T["sweep"],
        "table_certificate_gap_N10_gamma3_4": {"n1_rho1_2": T["gapA"], "n2_rho1_2": T["gapB"]},
        "table_deterministic_tiebreak_N3_gamma1_2_n3": T["det"],
        "average_no_alignment": T["avg"],
        "minimax_bruteforce": T["mm"],
        "threshold_checks": T["thr"],
        "table_n_nondependence_band_N3_gamma1_2_p2_5": T["band"],
        "table_n_nondependence_nonmono_N3_gamma2_5_p9_20": T["nonmono"],
        "et_definition_checks": T["et_checks"],
        "boundary_checks_F1_F5_F6": bnd,
    }
    payload = conv(payload)
    payload["meta"]["json_keys"] = list(payload.keys())
    return payload


def main():
    payload = build_results()
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    c = payload["checks"]
    print("WROTE", RESULT_PATH, RESULT_PATH.stat().st_size, "bytes")
    print("checks:",
          "enum_vs_closed=", c["enumeration_vs_closed_form_grid_checks"],
          "identity=", c["identity_enumeration_checks"],
          "sign_ok=", c["sign_trichotomy_checks_ok"],
          "sign_fail=", len(c["sign_trichotomy_fail"]),
          "sequence=", c["sequence_bruteforce_checks"],
          "threshold=", c["threshold_equivalence_checks"],
          "f1_char=", c["f1_characterization_checks"])
    for row in payload["table_main_N2_gamma3_4_rho4_5"]:
        print("main n=%d delta=%s Et_true=%s Et_corr=%s" % (row["n"], row["delta"]["exact"],
                                                           row["Et_true"]["exact"] if row["Et_true"] else None,
                                                           row["Et_correction"]["exact"] if row["Et_correction"] else None))


if __name__ == "__main__":
    main()
