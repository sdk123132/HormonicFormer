import json, os, statistics as st
R = os.path.join(os.path.dirname(__file__), "runs")
d = json.load(open(os.path.join(R, "results_stream1b.json"), encoding="utf-8"))
for r in d:
    if r["arm"] != "fixed20": continue
    warm = [x for x in r["log"] if x[0] >= 100]
    clean = [x[5] for x in warm if x[2] == 0]; noisy = [x[5] for x in warm if x[2] == 1]
    def q(a, ps): 
        s = sorted(a); return [round(s[int(p * (len(s)-1))], 4) for p in ps]
    for name, arr in (("clean", clean), ("noisy", noisy)):
        pos = [max(v - 0.03, 0) for v in arr]
        print("seed", r["seed"], name, "n", len(arr), "sig q10/50/90/99", q(arr, [.1,.5,.9,.99]),
              "frac>0.03", round(sum(1 for v in arr if v > 0.03)/len(arr), 3), "mean_pos", round(st.mean(pos), 4), "max_pos", round(max(pos), 3))
    allpos = [max(v - 0.03, 0) for v in [x[5] for x in warm]]
    print("seed", r["seed"], "overall mean(max(sig-0.03,0)) =", round(st.mean(allpos), 4))
