"""Probe 5 (B): surprise-modulated forgetting gate on the online multi-switch stream.

All arms use lr = 2e-3 constant (best constant from probe 4b), gla_pm2 backbone,
same 8-segment stream as probe 4 (alternating clean / 5% random-char noise), seeds 0/1.

Neuromodulation action space = the memory decay gate (Hebbian forgetting rate):
  decay_logits = w_decay(x) + decay_offset
  larger offset -> lambda closer to 1 -> retain longer;  negative offset -> forget faster.
Arms:
  base       : decay_offset = 0
  gate_neg   : decay_offset = -min(gate_max, gate_gain * max(sig_t - gate_thr, 0))
               (positive surprise -> faster forgetting)
  gate_pos   : decay_offset = +min(gate_max, gate_gain * max(sig_t - gate_thr, 0))
               (positive surprise -> stronger retention; exploratory opposite direction)
  gate_const : constant decay_offset = const_off (-0.11), matched to the mean offset of gate_neg
sig_t = (EMA20(loss) - EMA150(loss)) / EMA150(loss) computed from previous training steps.
During clean held-out validation, decay_offset is set to 0 for all arms and restored afterwards.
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
from rescue_lm import CharLM, CausalGatedLinearAttn, DEV  # noqa: E402
from rsi_probe_stream import load_domains, fixed_eval_batches, evaluate, SEGMENTS  # noqa: E402

torch.set_num_threads(2)


def set_decay_offset(model, val):
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, CausalGatedLinearAttn):
                m.decay_offset.fill_(float(val))


def eval_with_zero_offset(model, batches):
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, CausalGatedLinearAttn):
                m._saved_off = float(m.decay_offset.item())
                m.decay_offset.fill_(0.0)
    loss, ppl = evaluate(model, batches)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, CausalGatedLinearAttn):
                m.decay_offset.fill_(getattr(m, "_saved_off", 0.0))
    return loss, ppl


def offset_for(arm, sig, args):
    pos = max(sig - args.gate_thr, 0.0)
    if arm == "base":
        return 0.0
    if arm == "gate_neg":
        return -min(args.gate_max, args.gate_gain * pos)
    if arm == "gate_pos":
        return min(args.gate_max, args.gate_gain * pos)
    if arm == "gate_const":
        return args.const_off
    raise ValueError(arm)


def run_arm(arm, seed, args, doms, vocab):
    torch.manual_seed(seed)
    random.seed(seed)
    model = CharLM(vocab, args.d, args.layers, args.heads, "gla_pm2", args.seq).to(DEV)
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95))
    eval_b = {k: fixed_eval_batches(v[1], args.seq) for k, v in doms.items()}
    fast = slow = None
    log = []
    val_records = []
    t0 = time.time()
    for step in range(args.total_steps):
        seg = step // args.seg_len
        dom, noisy = SEGMENTS[seg % len(SEGMENTS)]
        tr = doms[dom][0]
        sig_prev = 0.0 if fast is None else (fast - slow) / max(abs(slow), 1e-6)
        off = offset_for(arm, sig_prev, args)
        set_decay_offset(model, off)
        warm = min(1.0, (step + 1) / args.warmup)
        for gp in opt.param_groups:
            gp["lr"] = args.lr * warm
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
        log.append([step, seg, int(noisy), round(cur, 4), round(off, 4), round(sig_now, 4)])
        if (step + 1) % args.seg_len == 0:
            _, vppl = eval_with_zero_offset(model, eval_b[dom])
            val_records.append({"seg": seg, "domain": dom, "noisy": noisy, "step": step + 1, "val_ppl": round(vppl, 3)})
            print("[%s s%d] seg %d (%s%s) end step %d | val_ppl %.2f | off_last %.3f | %.0fs"
                  % (arm, seed, seg, dom, "-noisy" if noisy else "", step + 1, vppl, off, time.time() - t0), flush=True)
    elapsed = time.time() - t0
    val_mean = sum(r["val_ppl"] for r in val_records) / len(val_records)
    res = {"arm": arm, "seed": seed, "params": nparams, "elapsed_s": round(elapsed, 1),
           "val_records": val_records, "val_ppl_seg_mean": round(val_mean, 3), "log": log}
    print("DONE %s seed %d params %d seg_val_mean %.2f elapsed %.0fs" % (arm, seed, nparams, val_mean, elapsed), flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default="base,gate_neg,gate_pos,gate_const")
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--seg_len", type=int, default=300)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--noise_p", type=float, default=0.05)
    p.add_argument("--ema_fast", type=float, default=0.95)
    p.add_argument("--ema_slow", type=float, default=0.99333)
    p.add_argument("--gate_thr", type=float, default=0.03)
    p.add_argument("--gate_gain", type=float, default=4.0)
    p.add_argument("--gate_max", type=float, default=1.5)
    p.add_argument("--const_off", type=float, default=-0.11)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--tag", default="gate1")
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
    print("data: domains %s | vocab %d | dev %s | threads %d | steps %d | lr %.4f | noise_p %.3f"
          % ({k: (len(v[0]), len(v[1])) for k, v in doms.items()}, vocab, DEV,
             torch.get_num_threads(), args.total_steps, args.lr, args.noise_p), flush=True)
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
