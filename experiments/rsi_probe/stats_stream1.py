import json, os, statistics as st
p = os.path.join(os.path.dirname(__file__), "runs", "results_stream1.json")
d = json.load(open(p, encoding="utf-8"))
print("runs:", [(r["arm"], r["seed"]) for r in d])
out = []
for r in d:
    log = r["log"]  # [step, seg, noisy, loss, lr, sig, scale, s0]
    warm = [x for x in log if x[0] >= 100]
    loss_all = st.mean([x[3] for x in warm])
    clean = [x[3] for x in warm if x[2] == 0]
    noisy = [x[3] for x in warm if x[2] == 1]
    # per segment early/late 100 step losses
    segs = {}
    for x in log:
        segs.setdefault(x[1], []).append(x)
    early, late, seg_mean = [], [], []
    for s, xs in sorted(segs.items()):
        ls = [x[3] for x in xs]
        e = st.mean(ls[:100]) if len(ls) >= 100 else st.mean(ls)
        l = st.mean(ls[-100:]) if len(ls) >= 100 else st.mean(ls)
        early.append(e); late.append(l); seg_mean.append(st.mean(ls))
    lrs = [x[4] for x in warm]
    pulses = sum(1 for x in warm if x[4] > 1.3 * 1e-3)
    # pulses in clean vs noisy segments: steps where lr>1.3e-3 and seg noise state
    pulse_clean = sum(1 for x in warm if x[4] > 1.3e-3 and x[2] == 0)
    pulse_noisy = sum(1 for x in warm if x[4] > 1.3e-3 and x[2] == 1)
    s0s = [x[7] for x in warm]
    out.append((r["arm"], r["seed"], r["val_ppl_seg_mean"], round(loss_all,4), round(st.mean(clean),4), round(st.mean(noisy),4),
                round(st.mean(early),4), round(st.mean(late),4), round(st.mean(lrs),6), max(lrs), pulses, pulse_clean, pulse_noisy,
                round(min(s0s),4), round(max(s0s),4), [v["val_ppl"] for v in r["val_records"]]))
print("%-8s s | segValMean | lossAll | clean | noisy | early | late | lrMean | lrMax | pulses(clean/noisy) | s0[min,max] | val_by_seg" % "arm")
for o in sorted(out):
    print("%-8s %d | %7.2f | %.4f | %.4f | %.4f | %.3f | %.3f | %.5f | %.4f | %d (%d/%d) | [%.3f,%.3f] | %s" % (
        o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7], o[8], o[9], o[10], o[11], o[12], o[13], o[14], o[15]))
