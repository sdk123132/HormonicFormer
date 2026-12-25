"""A + C + environmental noise probe: online multi-switch stream with a
self-modifying controller (self-calibrating threshold) inside the bio-inspired backbone.

Stream (8 segments x seg_len steps; default 8 x 300 = 2400):
  domains cycle S (tinyshakespeare), W1 (WikiText-2 first half), W2 (second half)
  segment list: S, W1, W2, S, W1, W2, S, W1 ; odd segments are NOISY
  noise: each token is replaced by a uniformly random char with prob noise_p
  (same RNG seed -> identical stream and noise masks across arms).
Controllers (all share gla_pm2 backbone, batch 64, seq 256, AdamW):
  fixed   : warmup 100 then lr = 1e-3 constant
  cosine  : warmup 100 then cosine 1e-3 -> 1e-4 over total steps
  selfmod3: probe-3 asymmetric rule, static threshold s0=0.03:
            lr = 1e-3 * (1 + boost * sigmoid(60*(sig - 0.03))), floor = 1e-3
  selfmod4: same rule but the controller threshold modifies itself online:
            s0_t = clip(scale_c * EMA_0.995(|sig_t|), s0_min, s0_max)
            (old/new exchange: selfmod3 = old controller, selfmod4 = new)
Metrics: per-step training loss log; at every segment end, clean held-out val PPL
of the current domain; post-hoc stream loss, early/late segment loss, clean/noisy split.
"""
import argparse
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rescue"))

import torch
import torch.nn.functional as F
from rescue_lm import CharLM, DEV  # noqa: E402

torch.set_num_threads(2)

SEGMENTS = [("S", False), ("W1", True), ("W2", False), ("S", True),
            ("W1", False), ("W2", True), ("S", False), ("W1", True)]


def load_domains(rescue_data_dir):
    A = open(os.path.join(rescue_data_dir, "tinyshakespeare.txt"), encoding="utf-8").read()
    B = open(os.path.join(rescue_data_dir, "wikitext2_train.txt"), encoding="utf-8").read()
    chars = sorted(set(A) | set(B))
    stoi = {c: i for i, c in enumerate(chars)}
    ta = torch.tensor([stoi[c] for c in A], dtype=torch.long)
    tb = torch.tensor([stoi[c] for c in B], dtype=torch.long)

    def split(t, frac=0.05):
        n = int(len(t) * (1.0 - frac))
        return t[:n], t[n:]

    mid = len(tb) // 2
    doms = {"S": split(ta), "W1": split(tb[:mid]), "W2": split(tb[mid:])}
    return doms, len(chars)


def fixed_eval_batches(val, seq, n_windows=48, bs=16):
    ws = []
    for k in range(n_windows):
        s = k * seq
        if s + seq + 1 > len(val):
            break
        ws.append(val[s:s + seq + 1])
    chunk = torch.stack(ws)
    out = []
    for i in range(0, chunk.shape[0], bs):
        c = chunk[i:i + bs]
        out.append((c[:, :-1].contiguous().to(DEV), c[:, 1:].contiguous().to(DEV)))
    return out


def evaluate(model, batches):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for xb, yb in batches:
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
            tot += loss.item() * yb.numel()
            n += yb.numel()
    model.train()
    avg = tot / n
    return avg, math.exp(min(avg, 20.0))


def controller_lr(arm, step, args, sig, scale):
    warm = min(1.0, (step + 1) / args.warmup)
    if arm == "fixed":
        return args.lr_base * warm, args.asym_s0
    if arm == "fixed13":
        return args.lr_base * 1.3 * warm, args.asym_s0
    if arm == "fixed20":
        return args.lr_base * 2.0 * warm, args.asym_s0
    if arm == "cosine":
        if step < args.warmup:
            return args.lr_base * warm, args.asym_s0
        prog = (step - args.warmup) / max(1, args.total_steps - args.warmup)
        return args.lr_base * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))), args.asym_s0
    if arm == "selfmod3":
        z = args.asym_kappa * (sig - args.asym_s0)
        g = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        return args.lr_base * (1.0 + args.asym_boost * g) * warm, args.asym_s0
    if arm == "selfmod4":
        s0_t = max(args.s0_min, min(args.s0_max, args.scale_c * scale))
        z = args.asym_kappa * (sig - s0_t)
        g = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        return args.lr_base * (1.0 + args.asym_boost * g) * warm, s0_t
    raise ValueError(arm)


def run_arm(arm, seed, args, doms, vocab):
    torch.manual_seed(seed)
    random.seed(seed)
    model = CharLM(vocab, args.d, args.layers, args.heads, "gla_pm2", args.seq).to(DEV)
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_base, weight_decay=args.wd, betas=(0.9, 0.95))
    eval_b = {k: fixed_eval_batches(v[1], args.seq) for k, v in doms.items()}
    fast = slow = None
    scale = args.scale_init
    log = []
    val_records = []
    t0 = time.time()
    for step in range(args.total_steps):
        seg = step // args.seg_len
        dom, noisy = SEGMENTS[seg % len(SEGMENTS)]
        tr = doms[dom][0]
        sig_prev = 0.0 if fast is None else (fast - slow) / max(abs(slow), 1e-6)
        lr, s0_used = controller_lr(arm, step, args, sig_prev, scale)
        for gp in opt.param_groups:
            gp["lr"] = lr
        starts = torch.randint(0, len(tr) - args.seq - 2, (args.bs,))
        idx = starts[:, None] + torch.arange(args.seq + 1)[None, :]
        chunk = tr[idx]
        if noisy and args.noise_p > 0:
            r = torch.rand(chunk.shape)
            rnd = torch.randint(0, vocab, chunk.shape)
            chunk = torch.where(r < args.noise_p, rnd, chunk)
        xb = chunk[:, :-1].to(DEV, non_blocking=True)
        yb = chunk[:, 1:].to(DEV, non_blocking=True)
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        cur = float(loss.item())
        if fast is None:
            fast = slow = cur
        else:
            fast = args.ema_fast * fast + (1.0 - args.ema_fast) * cur
            slow = args.ema_slow * slow + (1.0 - args.ema_slow) * cur
        sig_now = (fast - slow) / max(abs(slow), 1e-6)
        scale = args.scale_alpha * scale + (1.0 - args.scale_alpha) * abs(sig_now)
        log.append([step, seg, int(noisy), round(cur, 4), round(lr, 6),
                    round(sig_now, 4), round(scale, 4), round(s0_used, 4)])
        if (step + 1) % args.seg_len == 0:
            _, vppl = evaluate(model, eval_b[dom])
            val_records.append({"seg": seg, "domain": dom, "noisy": noisy,
                                "step": step + 1, "val_ppl": round(vppl, 3)})
            print("[%s s%d] seg %d (%s%s) end step %d | val_ppl %.2f | lr_last %.5f | s0 %.3f | %.0fs"
                  % (arm, seed, seg, dom, "-noisy" if noisy else "", step + 1, vppl, lr, s0_used, time.time() - t0), flush=True)
    elapsed = time.time() - t0
    val_mean = sum(r["val_ppl"] for r in val_records) / len(val_records)
    res = {"arm": arm, "seed": seed, "params": nparams, "elapsed_s": round(elapsed, 1),
           "val_records": val_records, "val_ppl_seg_mean": round(val_mean, 3), "log": log}
    print("DONE %s seed %d params %d seg_val_mean %.2f elapsed %.0fs"
          % (arm, seed, nparams, val_mean, elapsed), flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default="fixed,cosine,selfmod3,selfmod4")
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--seg_len", type=int, default=300)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--lr_base", type=float, default=1e-3)
    p.add_argument("--noise_p", type=float, default=0.05)
    p.add_argument("--ema_fast", type=float, default=0.95)
    p.add_argument("--ema_slow", type=float, default=0.99333)
    p.add_argument("--asym_kappa", type=float, default=60.0)
    p.add_argument("--asym_s0", type=float, default=0.03)
    p.add_argument("--asym_boost", type=float, default=1.0)
    p.add_argument("--scale_c", type=float, default=3.0)
    p.add_argument("--scale_alpha", type=float, default=0.995)
    p.add_argument("--scale_init", type=float, default=0.01)
    p.add_argument("--s0_min", type=float, default=0.02)
    p.add_argument("--s0_max", type=float, default=0.20)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--tag", default="stream1")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.total_steps = len(SEGMENTS) * args.seg_len
    outdir = os.path.join(HERE, "runs")
    os.makedirs(outdir, exist_ok=True)
    res_path = os.path.join(outdir, "results_%s.json" % args.tag)
    results = []
    seen = set()
    if args.resume and os.path.exists(res_path):
        results = json.load(open(res_path, encoding="utf-8"))
        seen = {(r["arm"], r["seed"]) for r in results}
    doms, vocab = load_domains(os.path.join(HERE, "..", "rescue", "data"))
    print("data: domains %s | vocab %d | dev %s | threads %d | steps %d | noise_p %.3f"
          % ({k: (len(v[0]), len(v[1])) for k, v in doms.items()}, vocab, DEV,
             torch.get_num_threads(), args.total_steps, args.noise_p), flush=True)
    for arm in args.arms.split(","):
        for seed in [int(s) for s in args.seeds.split(",")]:
            if (arm, seed) in seen:
                continue
            r = run_arm(arm, seed, args, doms, vocab)
            results.append(r)
            json.dump(results, open(res_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved ->", res_path, flush=True)


if __name__ == "__main__":
    main()
