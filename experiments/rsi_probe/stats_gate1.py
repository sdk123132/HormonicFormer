import json, os, statistics as st
from collections import defaultdict
R = os.path.join(os.path.dirname(__file__), "runs")
d = json.load(open(os.path.join(R, "results_gate1.json"), encoding="utf-8"))
print("runs:", sorted((r["arm"], r["seed"]) for r in d))
rows = []
for r in d:
    log = r["log"]  # [step, seg, noisy, loss, off, sig]
    warm = [x for x in log if x[0] >= 100]
    loss_all = st.mean([x[3] for x in warm])
    clean = st.mean([x[3] for x in warm if x[2] == 0]); noisy = st.mean([x[3] for x in warm if x[2] == 1])
    segs = {}
    for x in log: segs.setdefault(x[1], []).append(x)
    early = st.mean([st.mean([x[3] for x in xs[:100]]) for xs in segs.values() if len(xs) >= 100])
    late = st.mean([st.mean([x[3] for x in xs[-100:]]) for xs in segs.values() if len(xs) >= 100])
    offs = [x[4] for x in warm]; off_clean = [x[4] for x in warm if x[2] == 0]; off_noisy = [x[4] for x in warm if x[2] == 1]
    rows.append((r["arm"], r["seed"], r["val_ppl_seg_mean"], round(loss_all,4), round(clean,4), round(noisy,4),
                 round(early,3), round(late,3), round(st.mean(offs),4), round(st.mean(off_clean),4), round(st.mean(off_noisy),4),
                 [v["val_ppl"] for v in r["val_records"]]))
print("%-10s s | segValMean | lossAll | clean | noisy | early | late | offMean(clean/noisy) | val_by_seg" % "arm")
for o in sorted(rows):
    print("%-10s %d | %7.2f | %.4f | %.4f | %.4f | %.3f | %.3f | %.3f (%.3f/%.3f) | %s" % (o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7], o[8], o[9], o[10], o[11]))
agg = defaultdict(list)
for o in rows: agg[o[0]].append(o)
print("-- seed means --")
for a, rs in sorted(agg.items()):
    print("%-10s segValMean %.3f | lossAll %.4f | clean %.4f | noisy %.4f" % (a, st.mean([r[2] for r in rs]), st.mean([r[3] for r in rs]), st.mean([r[4] for r in rs]), st.mean([r[5] for r in rs])))
