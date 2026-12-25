"""RSI probe 1: self-driven plasticity on a non-stationary character stream.

Bio-inspired micro-prototype inside the HormonicFormer project:
  - backbone: Hebbian fast-weight memory (gated linear attention) 'gla_pm2'
    from experiments/rescue/rescue_lm.py (strictly causal, verified there).
  - self-modification: the neuromodulator "surprise" (DA-like) signal = fast EMA
    of training loss minus slow EMA. It modulates the model's own global learning
    rate (metaplasticity) with no external clock:
        lr_t = lr_min + (lr_max - lr_min) * sigmoid(kappa * (fast_t - slow_t) + bias)
  - task: non-stationary stream. Phase 1: tinyshakespeare chars (1500 steps).
    Phase 2: WikiText-2 chars (1500 steps). Shared char vocabulary.
  - arms (equal steps / equal wall-clock):
      fixed   : warmup 100 then constant lr_base=1e-3
      cosine  : warmup 100 then cosine from 1e-3 to 1e-4 over the full 3000 steps
      selfmod : surprise-driven lr in [2e-4, 2e-3] (internal signal only)
      selfmod2: detrended relative surprise (fast EMA20 - med EMA150)/med EMA150,
                lr_t = lr_min + (lr_max-lr_min)*sigmoid(rel_kappa*sig_t + rel_bias)
      selfmod3: asymmetric rule on the same relative surprise: lr never drops below lr_base;
                lr_t = lr_base * (1 + asym_boost * sigmoid(asym_kappa*(sig_t - asym_s0)))
  - metrics: val PPL on phase-2 domain (WikiText-2) at step 0, at switch (1500),
    then every 150 steps of phase 2; val PPL on phase-1 domain (forgetting).
"""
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
from rescue_lm import CharLM, DEV  # noqa: E402  (rescue_lm pins torch threads to 2)

torch.set_num_threads(2)


def load_streams(rescue_data_dir):
    a_path = os.path.join(rescue_data_dir, "tinyshakespeare.txt")
    b_path = os.path.join(rescue_data_dir, "wikitext2_train.txt")
    A = open(a_path, encoding="utf-8").read()
    B = open(b_path, encoding="utf-8").read()
    chars = sorted(set(A) | set(B))
    stoi = {c: i for i, c in enumerate(chars)}
    ta = torch.tensor([stoi[c] for c in A], dtype=torch.long)
    tb = torch.tensor([stoi[c] for c in B], dtype=torch.long)

    def split(t, frac=0.05):
        n = int(len(t) * (1.0 - frac))
        return t[:n], t[n:]

    return split(ta), split(tb), len(chars)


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


def lr_for(arm, step, args, fast, slow):
    warm = min(1.0, (step + 1) / args.warmup)
    if arm == "fixed":
        return args.lr_base * warm
    if arm == "cosine":
        if step < args.warmup:
            return args.lr_base * warm
        prog = (step - args.warmup) / max(1, args.total_steps - args.warmup)
        return args.lr_base * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
    if arm == "selfmod":
        sig = 0.0 if fast is None else (fast - slow)
        z = args.kappa * sig + args.bias
        g = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        lr = args.lr_min + (args.lr_max - args.lr_min) * g
        return lr * warm
    if arm == "selfmod2":
        sig = 0.0 if fast is None else (fast - slow) / max(abs(slow), 1e-6)
        z = args.rel_kappa * sig + args.rel_bias
        g = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        lr = args.lr_min + (args.lr_max - args.lr_min) * g
        return lr * warm
    if arm == "selfmod3":
        sig = 0.0 if fast is None else (fast - slow) / max(abs(slow), 1e-6)
        z = args.asym_kappa * (sig - args.asym_s0)
        g = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        # floor at lr_base: negative surprise only relaxes the boost, never suppresses below baseline
        lr = args.lr_base * (1.0 + args.asym_boost * g)
        return lr * warm
    raise ValueError(arm)


def run_arm(arm, seed, args, streams, vocab):
    torch.manual_seed(seed)
    random.seed(seed)
    (a_tr, a_val), (b_tr, b_val), = streams
    model = CharLM(vocab, args.d, args.layers, args.heads, "gla_pm2", args.seq).to(DEV)
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_base, weight_decay=args.wd, betas=(0.9, 0.95))

    a_eval = fixed_eval_batches(a_val, args.seq)
    b_eval = fixed_eval_batches(b_val, args.seq)
    eval_steps = {0, args.phase1}
    eval_steps |= {args.phase1 + k * args.eval_every for k in range(1, (args.phase2 // args.eval_every) + 1)}
    eval_steps.add(args.total_steps)

    fast = slow = None
    evals = []
    log = []
    t0 = time.time()
    for step in range(args.total_steps):
        phase = 0 if step < args.phase1 else 1
        tr = a_tr if phase == 0 else b_tr
        if step in eval_steps:
            _, a_ppl = evaluate(model, a_eval)
            _, b_ppl = evaluate(model, b_eval)
            evals.append({"step": step, "phase": phase, "a_ppl": round(a_ppl, 3), "b_ppl": round(b_ppl, 3)})
            print("[%s s%d] step %4d | A_ppl %.2f | B_ppl %.2f | %.0fs" % (arm, seed, step, a_ppl, b_ppl, time.time() - t0), flush=True)
        lr = lr_for(arm, step, args, fast, slow)
        for gparam in opt.param_groups:
            gparam["lr"] = lr
        starts = torch.randint(0, len(tr) - args.seq - 2, (args.bs,))
        idx = starts[:, None] + torch.arange(args.seq + 1)[None, :]
        chunk = tr[idx]
        xb = chunk[:, :-1].to(DEV, non_blocking=True)
        yb = chunk[:, 1:].to(DEV, non_blocking=True)
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        cur = float(loss.item())
        if arm in ("selfmod2", "selfmod3"):
            a_fast, a_med = args.rel_fast, args.rel_med
        else:
            a_fast, a_med = args.ema_fast, args.ema_slow
        if fast is None:
            fast = slow = cur
        else:
            fast = a_fast * fast + (1.0 - a_fast) * cur
            slow = a_med * slow + (1.0 - a_med) * cur
        if step % 25 == 0:
            log.append([step, round(cur, 4), round(lr, 6), round(fast, 4), round(slow, 4)])
    if not evals or evals[-1]["step"] != args.total_steps:
        _, a_ppl = evaluate(model, a_eval)
        _, b_ppl = evaluate(model, b_eval)
        evals.append({"step": args.total_steps, "phase": 1, "a_ppl": round(a_ppl, 3), "b_ppl": round(b_ppl, 3)})
        print("[%s s%d] step %4d | A_ppl %.2f | B_ppl %.2f | %.0fs (final)" % (arm, seed, args.total_steps, a_ppl, b_ppl, time.time() - t0), flush=True)
    elapsed = time.time() - t0
    b_phase = [e for e in evals if e["step"] >= args.phase1]
    res = {"arm": arm, "seed": seed, "params": nparams, "elapsed_s": round(elapsed, 1),
           "evals": evals, "log": log,
           "b_ppl_switch": [e["b_ppl"] for e in evals if e["step"] == args.phase1][0],
           "b_ppl_final": [e["b_ppl"] for e in evals if e["step"] == args.total_steps][0],
           "a_ppl_switch": [e["a_ppl"] for e in evals if e["step"] == args.phase1][0],
           "a_ppl_final": evals[-1]["a_ppl"],
           "b_ppl_mean_phase2": round(sum(e["b_ppl"] for e in b_phase) / len(b_phase), 3)}
    print("DONE %s seed %d params %d switch_B %.2f final_B %.2f mean_B %.2f elapsed %.0fs"
          % (arm, seed, nparams, res["b_ppl_switch"], res["b_ppl_final"], res["b_ppl_mean_phase2"], elapsed), flush=True)
    return res


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default="fixed,cosine,selfmod")
    p.add_argument("--seeds", default="0")
    p.add_argument("--phase1", type=int, default=1500)
    p.add_argument("--phase2", type=int, default=1500)
    p.add_argument("--eval_every", type=int, default=150)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--lr_base", type=float, default=1e-3)
    p.add_argument("--lr_min", type=float, default=2e-4)
    p.add_argument("--lr_max", type=float, default=2e-3)
    p.add_argument("--kappa", type=float, default=4.0)
    p.add_argument("--bias", type=float, default=-0.5)
    p.add_argument("--ema_fast", type=float, default=0.98)
    p.add_argument("--ema_slow", type=float, default=0.998)
    p.add_argument("--rel_fast", type=float, default=0.95)      # EMA window ~20 steps
    p.add_argument("--rel_med", type=float, default=0.99333)    # EMA window ~150 steps
    p.add_argument("--rel_kappa", type=float, default=25.0)
    p.add_argument("--rel_bias", type=float, default=-0.4)
    p.add_argument("--asym_kappa", type=float, default=60.0)
    p.add_argument("--asym_s0", type=float, default=0.03)
    p.add_argument("--asym_boost", type=float, default=1.0)   # max lr = lr_base*(1+boost) = 2e-3
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--tag", default="probe1")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.total_steps = args.phase1 + args.phase2
    outdir = os.path.join(HERE, "runs")
    os.makedirs(outdir, exist_ok=True)
    res_path = os.path.join(outdir, "results_%s.json" % args.tag)
    results = []
    seen = set()
    if args.resume and os.path.exists(res_path):
        results = json.load(open(res_path, encoding="utf-8"))
        seen = {(r["arm"], r["seed"]) for r in results}
    rescue_data = os.path.join(HERE, "..", "rescue", "data")
    (a_tr, a_val), (b_tr, b_val), vocab = load_streams(rescue_data)
    streams = ((a_tr, a_val), (b_tr, b_val))
    print("data: A train/val %d/%d | B train/val %d/%d | vocab %d | dev %s | threads %d"
          % (len(a_tr), len(a_val), len(b_tr), len(b_val), vocab, DEV, torch.get_num_threads()), flush=True)
    for arm in args.arms.split(","):
        for seed in [int(s) for s in args.seeds.split(",")]:
            if (arm, seed) in seen:
                continue
            r = run_arm(arm, seed, args, streams, vocab)
            results.append(r)
            json.dump(results, open(res_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved ->", res_path, flush=True)


if __name__ == "__main__":
    main()
