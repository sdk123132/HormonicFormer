import json, os, statistics as st
p = os.path.join(os.path.dirname(__file__), "runs", "results_probe1.json")
d = json.load(open(p, encoding="utf-8"))
for r in d:
    ev = r["evals"]
    sw = [e for e in ev if e["step"] == 1500][0]; fn = [e for e in ev if e["step"] == 3000][0]
    p2 = [e["b_ppl"] for e in ev if e["step"] >= 1500]
    lr = [l[2] for l in r["log"] if l[0] >= 1500]
    sig = [l[3] - l[4] for l in r["log"] if l[0] >= 1500]
    print("%-7s s%d | B switch %.2f -> final %.2f | ratio %.3f | phase2 mean %.2f | B@1650 %.2f | A end %.2f | lr p2 min/max %.5f/%.5f | fast-slow p2 min/max %.3f/%.3f" % (
        r["arm"], r["seed"], sw["b_ppl"], fn["b_ppl"], fn["b_ppl"]/sw["b_ppl"], st.mean(p2), [e for e in ev if e["step"]==1650][0]["b_ppl"], fn["a_ppl"], min(lr), max(lr), min(sig), max(sig)))
