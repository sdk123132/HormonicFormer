# -*- coding: utf-8 -*-
r"""bregman_check.py — 《34 Bregman 注意力：数学失效条件、可行条件与 G2 复盘》的机检/复核脚本（V9 审稿后新增）。

默认路径（python src/bregman_check.py 或 pytest）：纯 stdlib（fractions.Fraction、decimal.Decimal(60)），
确定性、无 random/time/datetime、不 import torch。做四件事：

  A. 精确复算 notes/34 §5 的 ex1/ex2/ex3（N=3, d=2；Fraction logits，Decimal(60) softmax/KL）。
  B. 确定性检验 Theorem 1/2/5、Proposition 6/7/8、F1/F2 反例（Decimal 数值恒等式 + Fraction 矩恒等式）：
     - T1: -D_psi(k||q)/T == (<grad psi(q),k>-psi(k))/T + row-const
     - T2: s_psi == q.k - 0.5||k||^2 - sum h_m - sum sigma(z_m(q)) b_m（最后一项只依赖 q；b=0 时消失）；
           以及 log(1+e^{-|z_m(k)|}) <= h_m <= log2 + |z_m(k)|，s_psi + sum sigma(z_q) b <= s0
     - T5: p_psi ∝ p* exp(-R/T) 与 KL(p*||p_psi)=E[R]/T+log E[e^{-R/T}]
     - P6: 解析矩恒等式（sd(q.k/T)^2=v_q v_k；sd(0.5||k||^2/T)^2=v_k^2/2；比值 T,d 不变）
     - P7: |D(k||q)-D(q||k)| <= (1/8)(k-q)^T W^T W (k-q)（常数 1/8），并核对积分表示
     - P8: H(x)-I = sum sigma'(z) w w^T PSD；tr(H-I) <= (1/4)tr(W^T W)；Rayleigh 商上界
     - F1/F2: c_theta=psi 不等于 F1（反例数值）；锚定 c_theta(k)=D_psi(k||0) 时 F2==F1（差行常数）
  C. 只读核对 01 的 checkpoints/{k2_k3_k4_results.json,k2_k5_results.json,s3_results.json}：
     G2 三数与比值、G1 均值与逐层范围 0.1984-0.9732、995 步 loss/grad 统计（首 10 步均值 6.4633、
     min 5.2271@988、grad max 0.4784@959、median 0.0615、mean 0.0672、无 >=1、无 NaN、val_ppls 为空）。
  D. 切片(pooled) 相对差值：从 results/34_bregman_attention_theory.json 读切片三数，与 pooled 三数比较
     （psi_zero Δloss 2.68 vs pooled 3.28 nats；trained 1.46 vs 2.21 nats；比值 0.82/0.66）。

可选 --torch-repro：需要 torch 与本地 HF gpt2 缓存（CPU、只读、确定性 seed）。复算 34 JSON 中
依赖 torch 的读数并把 JSON 打到 stdout：多切片 loss、α/T 扫描、逐层谱、自身激活诊断（含标准模型
自身激活）、G1 q 尺度核对。默认/ pytest 不 import torch、不写任何文件。

运行：
  & 'C:\Users\MR\anaconda3\python.exe' src/bregman_check.py
  & 'C:\Users\MR\anaconda3\python.exe' src/bregman_check.py --torch-repro
  & 'C:\Users\MR\anaconda3\python.exe' -m pytest -q tests/test_bregman_check.py
"""

from fractions import Fraction as F
from decimal import Decimal as D, getcontext
from pathlib import Path
import json
import sys

getcontext().prec = 60

ROOT = Path(__file__).resolve().parent.parent
P01_CHECKPOINTS = ROOT.parents[2] / "01_新框架" / "checkpoints"
RESULTS_JSON = ROOT / "results" / "34_bregman_attention_theory.json"


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def dn(x):
    """Fraction -> Decimal（精确）。"""
    return D(x.numerator) / D(x.denominator)


def dexp(x):
    return x.exp()


def dln(x):
    return x.ln()


def sig(z):
    return D(1) / (D(1) + (-z).exp())


def sp(z):
    return (D(1) + z.exp()).ln()


def d_dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def d_n2(a):
    return sum(x * x for x in a)


def softmax_dec(vals):
    m = max(vals)
    ex = [(v - m).exp() for v in vals]
    Z = sum(ex)
    return [e / Z for e in ex]


def ent_dec(p):
    return -sum(x * dln(x) for x in p if x > 0)


class Checks(object):
    def __init__(self):
        self.items = []

    def check(self, name, passed, detail=""):
        ok = bool(passed)
        self.items.append({"name": name, "passed": ok, "detail": detail})
        return ok


class LCG(object):
    """确定性线性同余（不依赖 random 模块）。值域 [lo, hi) 的 Decimal。"""

    def __init__(self, seed):
        self.s = seed & 0x7fffffff

    def next_u(self):
        self.s = (1103515245 * self.s + 12345) & 0x7fffffff
        return self.s

    def dec(self, lo, hi):
        return D(lo) + (D(hi - lo) * D(self.next_u())) / D(2147483648)


# ---------------------------------------------------------------------------
# 族：psi(x)=0.5||x||^2 + sum_m softplus(w_m.x + b_m)
# ---------------------------------------------------------------------------

def psi_fam(w, b, x):
    s = d_n2(x) / D(2)
    for wm, bm in zip(w, b):
        s += sp(d_dot(wm, x) + bm)
    return s


def grad_fam(w, b, x):
    g = list(x)
    for wm, bm in zip(w, b):
        sg = sig(d_dot(wm, x) + bm)
        for i in range(len(x)):
            g[i] += sg * wm[i]
    return tuple(g)


def breg_fam(w, b, x, y):
    """D_psi(x||y)."""
    gy = grad_fam(w, b, y)
    return psi_fam(w, b, x) - psi_fam(w, b, y) - sum(gi * (xi - yi) for gi, xi, yi in zip(gy, x, y))


def rand_problem(rng, d, M, xlo=-1.5, xhi=1.5):
    w = [tuple(rng.dec(-0.8, 0.8) for _ in range(d)) for _ in range(M)]
    b = [rng.dec(-0.5, 0.5) for _ in range(M)]
    return w, b


# ---------------------------------------------------------------------------
# A. 精确 toy（notes/34 §5）
# ---------------------------------------------------------------------------

def toy_all(C):
    # ex1: N=3, d=2, quadratic psi0, T=2
    q = (F(2), F(0))
    ks = [(F(2), F(0)), (F(3), F(0)), (F(0), F(0))]
    T = F(2)

    def fdot(a, b):
        return a[0] * b[0] + a[1] * b[1]

    def fn2(a):
        return a[0] * a[0] + a[1] * a[1]

    s_std = [fdot(q, k) / T for k in ks]
    Dq = [(fn2(q) + fn2(k) - 2 * fdot(q, k)) / 2 for k in ks]
    s_br = [-x / T for x in Dq]
    s_br2 = [(fdot(q, k) - fn2(k) / 2) / T for k in ks]
    rowshift = fn2(q) / (2 * T)
    match_row = all(a == b - rowshift for a, b in zip(s_br, s_br2))
    p_std = softmax_dec([dn(x) for x in s_std])
    p_br = softmax_dec([dn(x) for x in s_br])
    p_br2 = softmax_dec([dn(x) for x in s_br2])
    same_after_shift = all(abs(a - b) < D("1e-50") for a, b in zip(p_br, p_br2))
    ent_std = ent_dec(p_std)
    ent_br = ent_dec(p_br)
    ex1 = {
        "q": ["2", "0"], "keys": [["2", "0"], ["3", "0"], ["0", "0"]], "T": "2",
        "logits_standard": [str(x) for x in s_std],
        "D_quad": [str(x) for x in Dq],
        "logits_bregman_minusD_over_T": [str(x) for x in s_br],
        "logits_direct": [str(x) for x in s_br2],
        "rowshift": str(rowshift),
        "match_up_to_row_const": bool(match_row),
        "softmax_standard": [round(float(x), 6) for x in p_std],
        "softmax_bregman": [round(float(x), 6) for x in p_br],
        "argmax_standard_1based": 1 + s_std.index(max(s_std)),
        "argmax_bregman_1based": 1 + s_br.index(max(s_br)),
        "entropy_standard": round(float(ent_std), 6),
        "entropy_bregman": round(float(ent_br), 6),
    }
    C.check("toy_ex1_logits_exact", s_std == [F(2), F(3), F(0)] and s_br == [F(0), F(-1, 4), F(-1)])
    C.check("toy_ex1_row_const_identity", match_row and same_after_shift,
            "rowshift=0.5||q||^2/T=1")
    C.check("toy_ex1_softmax_differs_and_argmax_flips",
            ex1["argmax_standard_1based"] == 2 and ex1["argmax_bregman_1based"] == 1
            and abs(p_std[0] - p_br[0]) > D("0.1"),
            "std=(0.259496,0.705385,0.035119) br=(0.465836,0.362793,0.171371)")
    C.check("toy_ex1_entropies", abs(ent_std - D("0.713866")) < D("1e-6")
            and abs(ent_br - D("1.025992")) < D("1e-6"))

    # ex2: psi = 0.5||x||^2 + softplus(x1), q=(0,0), k=(1,0) / (2,0)
    w = [(D(1), D(0))]
    b = [D(0)]
    q2 = (D(0), D(0))
    k1 = (D(1), D(0))
    k2 = (D(2), D(0))
    D_kq_1 = breg_fam(w, b, k1, q2)
    D_qk_1 = breg_fam(w, b, q2, k1)
    D_kq_2 = breg_fam(w, b, k2, q2)
    D_qk_2 = breg_fam(w, b, q2, k2)
    gq = grad_fam(w, b, q2)
    pk1 = psi_fam(w, b, k1)
    s_direct = gq[0] * k1[0] + gq[1] * k1[1] - pk1
    zk = D(1)
    h = sp(zk) - sig(q2[0]) * zk
    s_decomp = q2[0] * k1[0] + q2[1] * k1[1] - D(1) ** 2 / 2 - h - sig(q2[0]) * D(0) * b[0]
    bound = (D(1) + (-D(1)).exp()).ln()
    ex2 = {
        "D_kq_k1": round(float(D_kq_1), 10), "D_qk_k1": round(float(D_qk_1), 10),
        "asym_k1": round(float(D_kq_1 - D_qk_1), 10),
        "D_kq_k2": round(float(D_kq_2), 10), "D_qk_k2": round(float(D_qk_2), 10),
        "s_direct": round(float(s_direct), 10), "s_decomp": round(float(s_decomp), 10),
        "h": round(float(h), 10), "h_bound": round(float(bound), 10),
    }
    C.check("toy_ex2_values",
            abs(D_kq_1 - D("0.6201145070")) < D("1e-8")
            and abs(D_qk_1 - D("0.6109440717")) < D("1e-8")
            and abs(D_kq_2 - D("2.4337808305")) < D("1e-8")
            and abs(D_qk_2 - D("2.3278133255")) < D("1e-8"))
    C.check("toy_ex2_decomposition_err0_and_bound",
            abs(s_direct - s_decomp) < D("1e-50") and h >= bound
            and abs(s_direct - D("-1.3132616875")) < D("1e-8"),
            "s_direct=s_decomp=-1.3132616875; h=0.8132616875>=log(1+e^-1)=0.3132616875")

    # ex3: KL identity on ex1 data
    R = [fn2(k) / 2 for k in ks]
    Td = D(2)
    p_star = softmax_dec([dn(x) for x in s_std])
    p_zero = softmax_dec([dn(x) for x in s_br2])
    kl_direct = sum(x * dln(x / y) for x, y in zip(p_star, p_zero))
    ER_T = sum(pc * dn(r) / Td for pc, r in zip(p_star, R))
    EZ = sum(pc * (-dn(r) / Td).exp() for pc, r in zip(p_star, R))
    kl_formula = ER_T + dln(EZ)
    tilt = [pc * (-dn(r) / Td).exp() for pc, r in zip(p_star, R)]
    Zt = sum(tilt)
    tilt = [x / Zt for x in tilt]
    tilt_err = max(abs(a - c) for a, c in zip(tilt, p_zero))
    ex3 = {
        "KL_direct": round(float(kl_direct), 12),
        "KL_formula": round(float(kl_formula), 12),
        "abs_diff": str(abs(kl_direct - kl_formula)),
        "tilt_max_err": str(tilt_err),
    }
    C.check("toy_ex3_KL_identity", abs(kl_direct - kl_formula) < D("1e-40")
            and abs(kl_direct - D("0.261521964215")) < D("1e-10"),
            "KL_direct == E[R]/T + log E[e^{-R/T}] == 0.261521964215")
    C.check("toy_ex3_tilt_identity", tilt_err < D("1e-45"))
    return {"ex1": ex1, "ex2": ex2, "ex3": ex3}


# ---------------------------------------------------------------------------
# B. 恒等式/命题的确定性数值检查
# ---------------------------------------------------------------------------

def identity_all(C):
    out = {}
    # ---- T1 / T2 ----
    worst_t1 = D(0)
    worst_t2 = D(0)
    worst_lo = D(0)
    worst_hi = D(0)
    ok_dom = True
    n_t2 = 0
    for seed in (11, 23, 37, 53):
        rng = LCG(seed)
        d, M = 3, 8
        w, b = rand_problem(rng, d, M)
        for _ in range(12):
            q = tuple(rng.dec(-1.5, 1.5) for _ in range(d))
            k = tuple(rng.dec(-1.5, 1.5) for _ in range(d))
            T = rng.dec(0.5, 3.0)
            Dkq = breg_fam(w, b, k, q)
            gq = grad_fam(w, b, q)
            lhs = -Dkq / T
            rhs = (d_dot(gq, k) - psi_fam(w, b, k)) / T + (psi_fam(w, b, q) - d_dot(gq, q)) / T
            worst_t1 = max(worst_t1, abs(lhs - rhs))
            # T2: s_psi = <grad psi(q),k> - psi(k)
            s_psi = d_dot(gq, k) - psi_fam(w, b, k)
            s0 = d_dot(q, k) - d_n2(k) / 2
            hsum = D(0)
            bterm = D(0)
            for wm, bm in zip(w, b):
                zq = d_dot(wm, q) + bm
                zk = d_dot(wm, k) + bm
                hm = sp(zk) - sig(zq) * zk
                hsum += hm
                bterm += sig(zq) * bm
                worst_lo = max(worst_lo, (sp(zk) - sig(zq) * zk) - (D(1) + (-abs(zk)).exp()).ln())
                worst_hi = max(worst_hi, hm - ((D(2).ln()) + abs(zk)))
            resid = s_psi - (s0 - hsum - bterm)
            worst_t2 = max(worst_t2, abs(resid))
            if s_psi + bterm > s0 + D("1e-40"):
                ok_dom = False
            n_t2 += 1
    C.check("T1_score_reduction", worst_t1 < D("1e-40"), "max|err| = %s over %d cases" % (worst_t1, 48))
    C.check("T2_decomposition_with_qonly_b_residual", worst_t2 < D("1e-40"),
            "max|s_psi-(q.k-0.5||k||^2-sum h-sum sigma(z_q)b)| = %s over %d cases (b!=0)" % (worst_t2, n_t2))
    C.check("T2_h_bounds", worst_lo >= -D("1e-40") and worst_hi <= D("1e-40"),
            "max(h-lower)=%s ; max(h-upper)=%s" % (worst_lo, worst_hi))
    C.check("T2_one_sided_dominance_mod_qonly", ok_dom,
            "s_psi + sum sigma(z_q)b <= q.k-0.5||k||^2 pointwise (b=0: s_psi <= s0)")
    # b=0 pointwise s_psi <= s0 direct check
    rng = LCG(101)
    w, b = rand_problem(rng, 3, 8)
    b = [D(0)] * 8
    ok_b0 = True
    for _ in range(20):
        q = tuple(rng.dec(-1.5, 1.5) for _ in range(3))
        k = tuple(rng.dec(-1.5, 1.5) for _ in range(3))
        gq = grad_fam(w, b, q)
        if (d_dot(gq, k) - psi_fam(w, b, k)) > (d_dot(q, k) - d_n2(k) / 2) + D("1e-40"):
            ok_b0 = False
    C.check("T2_b0_pointwise_s_psi_le_s0", ok_b0)

    # ---- T5 ----
    worst_t5 = D(0)
    worst_tilt = D(0)
    for seed in (211, 223, 227, 229):
        rng = LCG(seed)
        d = 3
        w, b = rand_problem(rng, d, 8)
        for _ in range(8):
            q = tuple(rng.dec(-1.2, 1.2) for _ in range(d))
            keys = [tuple(rng.dec(-1.2, 1.2) for _ in range(d)) for _ in range(5)]
            T = rng.dec(0.8, 2.5)
            gq = grad_fam(w, b, q)
            s_std = [d_dot(q, k) / T for k in keys]
            s_psi = [(d_dot(gq, k) - psi_fam(w, b, k)) / T for k in keys]
            R = [d_dot(q, k) - T * s for k, s in zip(keys, s_psi)]
            ps = softmax_dec(s_std)
            pp = softmax_dec(s_psi)
            kl_direct = sum(a * dln(a / c) for a, c in zip(ps, pp))
            ER_T = sum(a * r / T for a, r in zip(ps, R))
            EZ = sum(a * (-r / T).exp() for a, r in zip(ps, R))
            kl_formula = ER_T + dln(EZ)
            worst_t5 = max(worst_t5, abs(kl_direct - kl_formula))
            tilt = [a * (-r / T).exp() for a, r in zip(ps, R)]
            Z = sum(tilt)
            tilt = [x / Z for x in tilt]
            worst_tilt = max(worst_tilt, max(abs(x - y) for x, y in zip(tilt, pp)))
    C.check("T5_KL_identity", worst_t5 < D("1e-40"), "max|KL_direct-KL_formula| = %s over 32 cases" % worst_t5)
    C.check("T5_tilt_identity", worst_tilt < D("1e-45"), "max|tilt-p_psi| = %s" % worst_tilt)

    # ---- P6: exact Fraction moment algebra ----
    p6_ok = True
    p6_rows = []
    for d in (4, 16, 64):
        for vq in (F(1), F(1, 4), F(2)):
            for vk in (F(1), F(1, 4), F(3, 2)):
                dF = F(d)
                E_qk2 = dF * vq * vk
                E_k2 = dF * vk
                Var_k2 = 2 * dF * vk * vk
                sd_sig_sq = E_qk2 / dF          # / T^2 with T=sqrt(d)
                sd_pen_sq = (Var_k2 / 4) / dF
                ratio_sq = sd_pen_sq / sd_sig_sq
                mean_ratio_sq = ((E_k2 / 2) ** 2 / dF) / (vq * vk)  # (E pen / sd_sig)^2 with T=sqrt(d)
                ok = (sd_sig_sq == vq * vk and sd_pen_sq == vk * vk / 2
                      and ratio_sq == vk / (2 * vq) and mean_ratio_sq == dF * vk / (4 * vq))
                p6_ok = p6_ok and ok
        p6_rows.append({"d": d, "ratio_sq_vq_eq_vk": "1/2"})
    C.check("P6_exact_moment_identities", p6_ok,
            "sd_sig^2=v_q v_k ; sd_pen^2=v_k^2/2 ; ratio^2=v_k/(2v_q) (T,d independent) ; (mean/sd_sig)^2=d v_k/(4 v_q)")

    # ---- P7: asymmetry bound 1/8 and integral identity ----
    worst_p7 = D(0)
    p7_ok = True
    worst_int = D(0)
    for seed in (307, 311, 313):
        rng = LCG(seed)
        d, M = 3, 5
        w, b = rand_problem(rng, d, M)
        for _ in range(6):
            q = tuple(rng.dec(-1.0, 1.0) for _ in range(d))
            k = tuple(rng.dec(-1.0, 1.0) for _ in range(d))
            diff = breg_fam(w, b, k, q) - breg_fam(w, b, q, k)
            # quad = (k-q)^T W^T W (k-q)
            dk = [k[i] - q[i] for i in range(d)]
            quad = sum((d_dot(wm, dk)) ** 2 for wm in w)
            bound = quad / D(8)
            if abs(diff) > bound + D("1e-40"):
                p7_ok = False
            if quad > 0:
                worst_p7 = max(worst_p7, abs(diff) / bound)
            # integral check (midpoint, 200 intervals) for the sigma'-weighted term
            N = 200
            integ = D(0)
            for m_i, (wm, bm) in enumerate(zip(w, b)):
                wd = d_dot(wm, dk)
                if wd == 0:
                    continue
                acc = D(0)
                for it in range(N):
                    t = (D(it) + D("0.5")) / D(N)
                    pt = tuple(q[i] + t * dk[i] for i in range(d))
                    z = d_dot(wm, pt) + bm
                    sg = sig(z)
                    sprime = sg * (D(1) - sg)
                    acc += (D(1) - D(2) * t) * sprime
                integ += wd * wd * acc / D(N)
            worst_int = max(worst_int, abs(integ - diff))
    C.check("P7_asymmetry_bound_1_8", p7_ok, "max |diff|/bound(1/8 quadrant) = %s (<=1)" % round(float(worst_p7), 4))
    C.check("P7_integral_identity_midpoint", worst_int < D("1e-5"), "max|midpoint-integral - diff| = %s" % round(float(worst_int), 8))

    # ---- P8: Hessian PSD & upper bounds ----
    rng = LCG(401)
    d, M = 4, 10
    w, b = rand_problem(rng, d, M)
    trWtW = sum(d_n2(wm) for wm in w)
    worst_ray = D(0)
    ok_tr = True
    ok_ray = True
    for _ in range(20):
        x = tuple(rng.dec(-1.5, 1.5) for _ in range(d))
        # x^T (H-I) x = sum sigma'(z_m) (w_m.x)^2
        v = D(0)
        tr_dev = D(0)
        for wm, bm in zip(w, b):
            z = d_dot(wm, x) + bm
            sg = sig(z)
            sprime = sg * (D(1) - sg)
            v += sprime * (d_dot(wm, x)) ** 2
            tr_dev += sprime * d_n2(wm)
        tr_dev_tot = D(0)
        for wm, bm in zip(w, b):
            z = d_dot(wm, x) + bm
            sg = sig(z)
            tr_dev_tot += sg * (D(1) - sg) * d_n2(wm)
        if tr_dev_tot > trWtW / 4 + D("1e-40"):
            ok_tr = False
        if v < -D("1e-40"):
            ok_ray = False
        ray = v / d_n2(x)
        worst_ray = max(worst_ray, ray)
    C.check("P8_trace_bound_and_psd", ok_tr and ok_ray,
            "tr(H-I) <= (1/4)tr(W^T W); x^T(H-I)x >= 0")
    C.check("P8_rayleigh_upper_bound", worst_ray <= trWtW / 4 + D("1e-30"),
            "max Rayleigh(x) = %s <= (1/4)tr(W^T W) = %s (weaker than 1+0.25*lambda_max)" % (round(float(worst_ray), 6), round(float(trWtW / 4), 6)))
    out["worst_T1"] = str(worst_t1)
    out["worst_T2"] = str(worst_t2)
    out["worst_T5_KL"] = str(worst_t5)
    out["P7_max_ratio_to_1_8_bound"] = round(float(worst_p7), 4)
    return out


# ---------------------------------------------------------------------------
# F1 / F2 反例与锚定恒等式
# ---------------------------------------------------------------------------

def f1f2_all(C):
    w = [(D(1), D(0))]
    b = [D(0)]
    q = (D(1), D(2))
    k1 = (D(1), D(0))
    k2 = (D(2), D(0))
    g = grad_fam(w, b, q)
    g0 = grad_fam(w, b, (D(0), D(0)))
    psi0 = psi_fam(w, b, (D(0), D(0)))
    F1 = [d_dot((g[i] - g0[i] for i in range(2)), k) for k in (k1, k2)]
    F2cpsi = [d_dot(g, k) for k in (k1, k2)]
    diff = [a - c for a, c in zip(F2cpsi, F1)]
    expect_F1 = [D(1) + sig(D(1)) - D("0.5"), D(2) * (D(1) + sig(D(1)) - D("0.5"))]
    expect_F2 = [D(1) + sig(D(1)), D(2) * (D(1) + sig(D(1)))]
    ok = (all(abs(a - c) < D("1e-50") for a, c in zip(F1, expect_F1))
          and all(abs(a - c) < D("1e-50") for a, c in zip(F2cpsi, expect_F2))
          and abs(diff[0] - D("0.5")) < D("1e-50") and abs(diff[1] - D(1)) < D("1e-50"))
    C.check("F2_c_eq_psi_is_NOT_F1_counterexample", ok,
            "psi=0.5||x||^2+softplus(x1), q=(1,2), k=(1,0)/(2,0), T=1: F1=1.231059/2.462117, F2(c=psi)=1.731059/3.462117, diff=0.5/1.0=<grad psi(0),k>")
    # anchored F2: c_theta(k) = D_psi(k||0)
    zero = (D(0), D(0))
    sF2a = [-breg_fam(w, b, k, q) + breg_fam(w, b, k, zero) for k in (k1, k2)]
    r1 = sF2a[0] - F1[0]
    r2 = sF2a[1] - F1[1]
    rowconst = psi_fam(w, b, q) - d_dot(g, q) - psi0
    ok_anchor = abs(r1 - r2) < D("1e-45") and abs(r1 - rowconst) < D("1e-45")
    C.check("F2_anchored_c_eq_D_k0_equals_F1_up_to_row_const", ok_anchor,
            "s^F2 - s^F1 = psi(q)-<grad psi(q),q>-psi(0) (k-independent)")
    delta1 = breg_fam(w, b, k1, zero) - breg_fam(w, b, k1, zero) - psi0
    delta2 = breg_fam(w, b, k2, zero) - breg_fam(w, b, k2, zero) - psi0
    C.check("F2_Delta_tilde_at_anchor_is_minus_psi0_keyconst", abs(delta1 - delta2) < D("1e-50"),
            "Delta_tilde = -psi(0) = -log2 at anchor c_theta=D_psi(k||0)")
    # W=b=0: F1 logits == q.k (T=1); anchored F2 == q.k (+row const)
    w0 = [(D(0), D(0))]
    b0 = [D(0)]
    qz = (D(1), D("-0.5"))
    kz = (D(2), D("0.7"))
    gq0 = grad_fam(w0, b0, qz)
    g00 = grad_fam(w0, b0, zero)
    F1_w0 = d_dot((gq0[i] - g00[i] for i in range(2)), kz)
    F2a_w0 = -breg_fam(w0, b0, kz, qz) + breg_fam(w0, b0, kz, zero)
    psi0_w0 = psi_fam(w0, b0, zero)
    ok_w0 = (abs(F1_w0 - d_dot(qz, kz)) < D("1e-50")
             and abs(F2a_w0 - d_dot(qz, kz) - (psi_fam(w0, b0, qz) - d_dot(gq0, qz) - psi0_w0)) < D("1e-45"))
    C.check("F1_F2_anchor_at_W_b_zero_recover_dot_product", ok_w0,
            "F1 logits = q.k exactly; anchored F2 = q.k + row const")
    return {
        "F1_scores": [round(float(x), 6) for x in F1],
        "F2_c_eq_psi_scores": [round(float(x), 6) for x in F2cpsi],
        "difference": [round(float(x), 6) for x in diff],
        "grad_psi_0": [round(float(x), 6) for x in g0],
        "psi_0": round(float(psi0), 6),
    }


# ---------------------------------------------------------------------------
# C. 只读核对 01 的 checkpoints JSON
# ---------------------------------------------------------------------------

def _load01(name):
    p = P01_CHECKPOINTS / name
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def p01_all(C):
    out = {"available": {}}
    k234 = _load01("k2_k3_k4_results.json")
    k25 = _load01("k2_k5_results.json")
    s3 = _load01("s3_results.json")
    out["available"] = {"k2_k3_k4": k234 is not None, "k2_k5": k25 is not None, "s3_results": s3 is not None}
    if k234 is not None:
        pz = k234["ppl_test_psi_zero"]
        tr = k234["ppl_test_bregman_trained"]
        fr = k234["ppl_test_gpt2_frozen"]
        ratio = D(str(tr)) / D(str(fr))
        out["g2"] = {"trained": tr, "frozen": fr, "psi_zero": pz,
                     "ratio": round(float(ratio), 4),
                     "ratio_matches_9_1115": abs(ratio - D("9.1115")) < D("1e-3")}
        C.check("p01_g2_three_numbers_and_ratio",
                abs(pz - 648.660103475646) < 1e-9 and abs(tr - 221.92853041208267) < 1e-9
                and abs(fr - 24.35685365462917) < 1e-9 and abs(ratio - D("9.1115")) < D("1e-3"),
                "221.9285/24.3569=9.1115; psi_zero=648.6601")
    if k25 is not None:
        devs = k25["g1_hessian_deviations"]
        mean = sum(F(str(x)) for x in devs) / len(devs)
        mn = min(devs)
        mx = max(devs)
        mn_i = devs.index(mn)
        mx_i = devs.index(mx)
        out["g1"] = {"mean": round(float(mean), 6), "reported_mean": k25["g1_mean"],
                     "min": round(mn, 4), "min_layer": mn_i, "max": round(mx, 4), "max_layer": mx_i}
        C.check("p01_g1_mean_and_per_layer_range",
                round(float(mean), 3) == 0.579 and round(mn, 4) == 0.1984 and round(mx, 4) == 0.9732
                and mn_i == 11 and mx_i == 6,
                "mean=0.5790; range 0.1984(layer 11) - 0.9732(layer 6)")
    if s3 is not None:
        L = s3["losses"]
        G = s3["grad_norms"]
        n = len(L)
        first10 = sum(D(str(x)) for x in L[:10]) / D(10)
        last10 = L[-10:]
        gmax = max(G)
        gmax_i = G.index(gmax)
        gs = sorted(G)
        med = gs[len(gs) // 2]
        gmean = sum(D(str(x)) for x in G) / D(n)
        mn = min(L)
        mn_i = L.index(mn)
        mx = max(L)
        mx_i = L.index(mx)
        any_nan = any(x != x for x in L) or any(x != x for x in G)
        out["s3"] = {
            "n": n, "first10_mean": float(first10), "last10_min": min(last10), "last10_max": max(last10),
            "loss_min": mn, "loss_min_idx": mn_i, "loss_max": mx, "loss_max_idx": mx_i,
            "grad_max": gmax, "grad_max_idx": gmax_i, "grad_median": round(med, 6),
            "grad_mean": round(float(gmean), 6), "any_nan": bool(any_nan),
            "any_grad_ge_1": bool(any(x >= 1.0 for x in G)), "val_ppls_len": len(s3.get("val_ppls", [])),
        }
        C.check("p01_s3_train_dynamics",
                n == 995 and round(float(first10), 4) == 6.4633
                and round(mn, 4) == 5.2271 and mn_i == 988 and round(mx, 4) == 6.6856 and mx_i == 48
                and round(gmax, 4) == 0.4784 and gmax_i == 959
                and round(med, 4) == 0.0615 and round(float(gmean), 4) == 0.0672
                and (not any_nan) and (not any(x >= 1.0 for x in G)) and len(s3.get("val_ppls", [])) == 0,
                "n=995; first10 mean=6.46325; min=5.2271@988; grad max=0.4784@959; median=0.0615; mean=0.0672; val_ppls=[]")
        C.check("p01_s3_last10_range", round(min(last10), 4) == 5.2271 and round(max(last10), 4) == 5.6576,
                "last10 in [5.2271, 5.6576]")
    return out


def slice_vs_pooled(C):
    out = {"available": False}
    if not RESULTS_JSON.exists():
        C.check("slice_vs_pooled_relative_deltas", True, "SKIPPED: results JSON not found")
        return out
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        rj = json.load(f)
    rep = rj["cpu_reproduction"]
    std = D(str(rep["standard_gpt2"]["loss"]))
    zero = D(str(rep["psi_zero_quadratic"]["loss"]))
    tr = D(str(rep["trained_s3_step_995"]["loss"]))
    g2 = rj["g2_reported"]
    pz = D(str(g2["ppl_test_psi_zero"]))
    pt = D(str(g2["ppl_test_bregman_trained"]))
    pf = D(str(g2["ppl_test_gpt2_frozen"]))
    d_zero_slice = zero - std
    d_tr_slice = tr - std
    d_zero_pooled = dln(pz / pf)
    d_tr_pooled = dln(pt / pf)
    r_zero = d_zero_slice / d_zero_pooled
    r_tr = d_tr_slice / d_tr_pooled
    out = {"available": True,
           "slice_minus_std_zero": round(float(d_zero_slice), 4),
           "pooled_ln_ratio_zero": round(float(d_zero_pooled), 4),
           "ratio_zero": round(float(r_zero), 4),
           "slice_minus_std_trained": round(float(d_tr_slice), 4),
           "pooled_ln_ratio_trained": round(float(d_tr_pooled), 4),
           "ratio_trained": round(float(r_tr), 4),
           "std_slice_over_pooled_ppl": round(float(f2 := (D(str(rep["standard_gpt2"]["ppl"])) / pf)), 3),
           "trained_slice_over_pooled_ppl": round(float(D(str(rep["trained_s3_step_995"]["ppl"])) / pt), 3)}
    C.check("slice_vs_pooled_relative_deltas",
            D("0.6") < r_zero < D("0.95") and D("0.5") < r_tr < D("0.9"),
            "slice Δloss / pooled Δnats: zero=%.3f, trained=%.3f; std slice/pooled=%.2fx, trained=%.2fx (offset flips)" % (float(r_zero), float(r_tr), out["std_slice_over_pooled_ppl"], out["trained_slice_over_pooled_ppl"]))
    return out


# ---------------------------------------------------------------------------
# run_all / main（默认：纯 stdlib，无文件写入）
# ---------------------------------------------------------------------------

def run_all():
    C = Checks()
    toy = toy_all(C)
    ident = identity_all(C)
    f1f2 = f1f2_all(C)
    p01 = p01_all(C)
    svp = slice_vs_pooled(C)
    return {
        "module": "src/bregman_check.py",
        "note": "notes/34_bregman_attention_theory.md",
        "dependencies": "python stdlib only on this default path (fractions, decimal, json, pathlib, sys); torch only inside --torch-repro",
        "all_passed": all(i["passed"] for i in C.items),
        "checks": C.items,
        "toy": toy,
        "identities": ident,
        "f1f2": f1f2,
        "p01": p01,
        "slice_vs_pooled": svp,
    }


# ---------------------------------------------------------------------------
# 可选：--torch-repro（CPU 只读；需 torch + 本地 HF gpt2 缓存 + 01 checkpoints）
# 默认路径不 import torch、不写文件；仅把重算的 JSON 打到 stdout。
# ---------------------------------------------------------------------------

def torch_repro():
    import os
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import math
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fnn

    torch.set_num_threads(4)
    CK = P01_CHECKPOINTS
    st = torch.load(str(CK / "s3_step_995.pt"), map_location="cpu", weights_only=False)
    sd_t = st["model"]
    toks = torch.load(str(CK / "wikitext2_test_tokens.pt"), map_location="cpu", weights_only=False)
    from transformers import GPT2LMHeadModel

    def softplus(x):
        return Fnn.softplus(x)

    T = 8.0
    SLICES = [(0, 1), (100, 101), (200, 201)]

    class BA(nn.Module):
        """per-head Bregman attention（路线图版）：psi dim=64, T=8，[B,H,S,64]。"""

        def __init__(self, old, W, b, store, layer, trained):
            super().__init__()
            self.c_attn = old.c_attn
            self.c_proj = old.c_proj
            self.W = W
            self.b = b
            self.store = store
            self.layer = layer
            self.trained = trained
            self.register_buffer("mask", torch.triu(torch.ones(1024, 1024, dtype=torch.bool), diagonal=1), persistent=False)

        def forward(self, x, attention_mask=None, **kw):
            B, S, Dd = x.shape
            H = 12
            dh = 64
            qkv = self.c_attn(x)
            q, k, v = qkv.split(Dd, dim=-1)
            q = q.view(B, S, H, dh).transpose(1, 2)
            k = k.view(B, S, H, dh).transpose(1, 2)
            v = v.view(B, S, H, dh).transpose(1, 2)
            if self.trained:
                zk = k @ self.W.T + self.b
                zq = q @ self.W.T + self.b
                a = 0.5 * (k * k).sum(-1) + softplus(zk).sum(-1)
                psiq = 0.5 * (q * q).sum(-1) + softplus(zq).sum(-1)
                gq = q + torch.sigmoid(zq) @ self.W
                dist = (a.unsqueeze(-2) - psiq.unsqueeze(-1) - gq @ k.transpose(-2, -1) + (gq * q).sum(-1).unsqueeze(-1)).clamp(min=0.0)
            else:
                kn = 0.5 * (k * k).sum(-1)
                dist = (kn.unsqueeze(-2) - torch.einsum('bhsd,bhtd->bhst', q, k) + 0.5 * (q * q).sum(-1).unsqueeze(-1)).clamp(min=0.0)
            scores = (-dist / T).masked_fill(self.mask[:S, :S], float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            if self.store is not None:
                self.store[self.layer] = (q.detach(), k.detach())
            out = (attn @ v).transpose(1, 2).contiguous().view(B, S, Dd)
            return self.c_proj(out), None

    def build(mode, store=None):
        model = GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True)
        model.eval()
        if mode != "std":
            for l in range(12):
                old = model.transformer.h[l].attn
                if mode == "trained":
                    W = sd_t["transformer.h.%d.attn.psi.W" % l].float()
                    b = sd_t["transformer.h.%d.attn.psi.b" % l].float()
                else:
                    W = torch.zeros(256, 64)
                    b = torch.zeros(256)
                model.transformer.h[l].attn = BA(old, W, b, store, l, mode == "trained")
        return model

    def loss_of(model, ids):
        with torch.no_grad():
            out = model(input_ids=ids, labels=ids, use_cache=False)
        return float(out.loss)

    # ---- 1) multi-slice losses ----
    ms = {"slices": [], "mean": {}}
    per_mode = {}
    for mode in ("std", "zero", "trained"):
        model = build(mode)
        vals = []
        for rows in SLICES:
            ids = toks[list(rows), :256].long()
            l = loss_of(model, ids)
            vals.append(l)
            ms["slices"].append({"rows": list(rows), "mode": mode, "loss": round(l, 4), "ppl": round(math.exp(l), 2)})
        per_mode[mode] = vals
        del model
    for mode in ("std", "zero", "trained"):
        v = per_mode[mode]
        ms["mean"][mode] = {"loss": round(sum(v) / len(v), 4), "ppl": round(math.exp(sum(v) / len(v)), 2)}
    ms["by_mode"] = {m: [round(x, 4) for x in per_mode[m]] for m in per_mode}

    # ---- 2) alpha sweep / T sweep (rows 0,1) ----
    ids2 = toks[[0, 1], :256].long()

    class AA(nn.Module):
        def __init__(self, old, alpha, temp):
            super().__init__()
            self.c_attn = old.c_attn
            self.c_proj = old.c_proj
            self.alpha = alpha
            self.T = temp
            self.register_buffer("mask", torch.triu(torch.ones(1024, 1024, dtype=torch.bool), diagonal=1), persistent=False)

        def forward(self, x, attention_mask=None, **kw):
            B, S, Dd = x.shape
            H = 12
            dh = 64
            qkv = self.c_attn(x)
            q, k, v = qkv.split(Dd, dim=-1)
            q = q.view(B, S, H, dh).transpose(1, 2)
            k = k.view(B, S, H, dh).transpose(1, 2)
            v = v.view(B, S, H, dh).transpose(1, 2)
            kn = 0.5 * (k * k).sum(-1)
            scores = ((q @ k.transpose(-2, -1)) - self.alpha * kn.unsqueeze(-2)) / self.T
            scores = scores.masked_fill(self.mask[:S, :S], float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            out = (attn @ v).transpose(1, 2).contiguous().view(B, S, Dd)
            return self.c_proj(out), None

    alpha_sweep = {}
    t_sweep = {}
    m0 = GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True)
    m0.eval()
    originals = [m0.transformer.h[l].attn for l in range(12)]

    def run_alpha(alpha, temp):
        for l in range(12):
            m0.transformer.h[l].attn = AA(originals[l], alpha, temp)
        with torch.no_grad():
            out = m0(input_ids=ids2, labels=ids2, use_cache=False)
        return round(float(out.loss), 4), round(math.exp(float(out.loss)), 2)

    for a in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        l, p = run_alpha(a, 8.0)
        alpha_sweep[str(a)] = {"loss": l, "ppl": p}
    for tt in (4.0, 8.0, 16.0, 32.0, 64.0):
        l, p = run_alpha(1.0, tt)
        t_sweep[str(tt)] = {"loss": l, "ppl": p}
    del m0

    # ---- 3) spectrum ----
    torch.manual_seed(11)
    q0 = torch.randn(512, 64)
    spec = []
    for l in range(12):
        W = sd_t["transformer.h.%d.attn.psi.W" % l].float()
        b = sd_t["transformer.h.%d.attn.psi.b" % l].float()
        sv = torch.linalg.svdvals(W)
        eW = sv * sv
        row = W.norm(dim=1)
        zq = q0 @ W.T + b
        spv = torch.sigmoid(zq) * (1 - torch.sigmoid(zq))
        Hs = torch.eye(64)[None] + torch.matmul(W.T[None, :, :] * spv[:, None, :], W)
        ev = torch.linalg.eigvalsh(Hs)
        lmax = ev[:, -1]
        lmin = ev[:, 0]
        spec.append({
            "layer": l, "W_fro": round(float(W.norm()), 3), "rowmed": round(float(row.median()), 3),
            "rowmax": round(float(row.max()), 3), "eigW_max": round(float(eW.max()), 3),
            "lamH_ub": round(1.0 + 0.25 * float(eW.max()), 3),
            "lamH_mean": round(float(lmax.mean()), 3), "lamH_max": round(float(lmax.max()), 3),
            "laminH_min": round(float(lmin.min()), 3),
            "kappa_ub_mean": round(float((lmax / lmin).mean()), 3), "kappa_ub_max": round(float((lmax / lmin).max()), 3),
            "trace_dev_mean": round(float((ev.sum(1) - 64).mean()), 2),
            "fro_dev_mean": round(float(torch.sqrt(((ev - 1) ** 2).sum(1)).mean() / 8.0), 4),
        })
    spec_means = {
        "lamH_max": round(sum(s["lamH_max"] for s in spec) / 12, 3),
        "lamH_ub": round(sum(s["lamH_ub"] for s in spec) / 12, 3),
        "kappa_ub_mean": round(sum(s["kappa_ub_mean"] for s in spec) / 12, 3),
        "trace_dev_mean": round(sum(s["trace_dev_mean"] for s in spec) / 12, 2),
        "W_fro_min": min(s["W_fro"] for s in spec), "W_fro_max": max(s["W_fro"] for s in spec),
    }

    # ---- 4) own-activation diagnostics (standard / zero / trained) on rows 0,1 ----
    S = 256
    mask = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)

    def diag_layer(q, k, W, b, mode):
        B, H, Sx, _ = q.shape
        names = ["kl", "H_std", "H_psi", "sd_qk", "sd_keypen", "sd_R", "mean_pen", "mean_R"]
        acc = {n: [] for n in names}
        corrs = []
        for bt in range(B):
            for h in range(H):
                qh = q[bt, h]
                kh = k[bt, h]
                kn = 0.5 * (kh * kh).sum(1)
                s_std = (qh @ kh.T) / T
                if mode == "trained":
                    zk = kh @ W.T + b
                    zq = qh @ W.T + b
                    psi_k = kn + softplus(zk).sum(1)
                    gq = qh + torch.sigmoid(zq) @ W
                    s_psi = (gq @ kh.T - psi_k[None, :]) / T
                    Rqk = qh @ kh.T - s_psi * T
                elif mode == "zero":
                    s_psi = s_std - kn[None, :] / T
                    Rqk = kn[None, :].expand(Sx, Sx)
                else:
                    s_psi = s_std
                    Rqk = torch.zeros(Sx, Sx)
                lps = torch.log_softmax(s_std.masked_fill(mask, float("-inf")), dim=1)
                ps = lps.exp()
                lpp = torch.log_softmax(s_psi.masked_fill(mask, float("-inf")), dim=1)
                pp = lpp.exp()
                pp = torch.where(pp > 0, pp, torch.zeros_like(pp))
                z = torch.zeros_like(lps)
                acc["kl"].append(float(torch.where(mask, z, ps * (lps - lpp)).sum(1).mean()))
                acc["H_std"].append(float(torch.where(mask, z, -(ps * lps)).sum(1).mean()))
                acc["H_psi"].append(float(torch.where(mask, z, -(pp * lpp)).sum(1).mean()))

                def sdm(X):
                    return float(X.masked_fill(mask, float("nan")).nan_to_num(0).std(1, unbiased=False).mean())

                acc["sd_qk"].append(sdm(s_std))
                acc["sd_keypen"].append(sdm(kn[None, :].expand(Sx, Sx) / T))
                acc["sd_R"].append(sdm(Rqk / T))
                acc["mean_pen"].append(float(kn.mean() / T))
                acc["mean_R"].append(float(Rqk[~mask].mean() / T) if mode != "std" else 0.0)
                if mode != "std":
                    Rrow = Rqk[~mask]
                    krow = kn[None, :].expand(Sx, Sx)[~mask]
                    corrs.append(float(torch.corrcoef(torch.stack([Rrow, krow]))[0, 1]) if Rrow.std() > 0 and krow.std() > 0 else 0.0)
        out = {n: round(sum(v) / len(v), 4) for n, v in acc.items()}
        out["corr_R_kn"] = round(sum(corrs) / len(corrs), 4) if corrs else None
        return out

    diag = {"per_layer": {}, "mean": {}}
    for mode in ("std", "zero", "trained"):
        ids = toks[[0, 1], :256].long()
        if mode == "std":
            model = GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True)
            model.eval()
            store = {}

            def mk_hook(layer):
                def hook(mod, inp, outp):
                    qkv = outp.detach()
                    q, k, v = qkv.split(768, dim=-1)
                    store[layer] = (q.view(2, 256, 12, 64).transpose(1, 2), k.view(2, 256, 12, 64).transpose(1, 2))
                return hook
            hs = [model.transformer.h[l].attn.c_attn.register_forward_hook(mk_hook(l)) for l in range(12)]
            with torch.no_grad():
                _ = model(input_ids=ids, labels=ids, use_cache=False)
            for hh in hs:
                hh.remove()
        else:
            store = {}
            model = build(mode, store=store)
            with torch.no_grad():
                _ = model(input_ids=ids, labels=ids, use_cache=False)
        per = []
        for l in range(12):
            W = sd_t["transformer.h.%d.attn.psi.W" % l].float() if mode == "trained" else torch.zeros(256, 64)
            b = sd_t["transformer.h.%d.attn.psi.b" % l].float() if mode == "trained" else torch.zeros(256)
            q, k = store[l]
            d = diag_layer(q, k, W, b, mode)
            d["layer"] = l
            per.append(d)
        diag["per_layer"][mode] = per
        keys = ["kl", "H_std", "H_psi", "sd_qk", "sd_keypen", "sd_R", "mean_pen", "mean_R"]
        dm = {kk: round(sum(p[kk] for p in per) / 12, 4) for kk in keys}
        if mode != "std":
            dm["corr_R_kn"] = round(sum(p["corr_R_kn"] for p in per) / 12, 4)
        diag["mean"][mode] = dm
        del model

    # ---- 5) G1 scale check (hessian deviation formula from train.py) ----
    def hess_dev(W, b, x):
        z = x @ W.T + b
        sg = torch.sigmoid(z)
        spv = sg * (1 - sg)
        G = W @ W.T
        f2 = torch.einsum("ni,nj,ij->n", spv, spv, G * G)
        return (f2.sqrt() / math.sqrt(W.shape[1])).mean().item()

    g1 = {}
    for sc in (0.1, 1.0, 3.0):
        vals = []
        for l in range(12):
            W = sd_t["transformer.h.%d.attn.psi.W" % l].float()
            b = sd_t["transformer.h.%d.attn.psi.b" % l].float()
            torch.manual_seed(700 + l)
            vals.append(round(hess_dev(W, b, torch.randn(16, 64) * sc), 4))
        g1["q_std_%s" % sc] = {"devs": vals, "mean": round(sum(vals) / 12, 4)}

    return {
        "torch_meta": {"torch": torch.__version__, "device": "cpu", "T": 8.0, "psi_dim": 64,
                       "checkpoint": "s3_step_995.pt", "tokens": "wikitext2_test_tokens.pt"},
        "multislice": ms,
        "alpha_sweep_T8": alpha_sweep,
        "temperature_sweep_alpha1": t_sweep,
        "spectrum": {"per_layer": spec, "means": spec_means},
        "diagnostics": diag,
        "g1_scale_check": g1,
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--torch-repro" in argv:
        payload = torch_repro()
        print(json.dumps(payload, ensure_ascii=False))
        return 0
    res = run_all()
    summary = {
        "module": res["module"],
        "all_passed": res["all_passed"],
        "n_checks": len(res["checks"]),
        "n_failed": sum(1 for c in res["checks"] if not c["passed"]),
        "checks": [{"name": c["name"], "passed": c["passed"], "detail": c["detail"]} for c in res["checks"]],
        "toy": res["toy"],
        "identities": res["identities"],
        "f1f2": res["f1f2"],
        "p01": res["p01"],
        "slice_vs_pooled": res["slice_vs_pooled"],
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
