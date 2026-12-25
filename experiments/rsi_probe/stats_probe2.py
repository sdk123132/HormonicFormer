import json, os, statistics as st
p = os.path.join(os.path.dirname(__file__), "runs", "results_probe2.json")
d = json.load(open(p, encoding="utf-8"))
for r in d:
    ev = r["evals"]; sw = [e for e in ev if e["step"]==1500][0]; fn = [e for e in ev if e["step"]==3000][0]
    p2 = [e["b_ppl"] for e in ev if e["step"] >= 1650]
    print("%-8s s%d | switch %.2f | @1650 %.2f | final %.2f | ratio %.3f | post-1650 mean %.2f | A_end %.2f" % (
        r["arm"], r["seed"], sw["b_ppl"], [e for e in ev if e["step"]==1650][0]["b_ppl"], fn["b_ppl"], fn["b_ppl"]/sw["b_ppl"], st.mean(p2), fn["a_ppl"]))
