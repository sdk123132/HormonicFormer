import json, statistics as st, os
R = os.path.join(os.path.dirname(__file__), "runs")
a = json.load(open(os.path.join(R, "results_wt2_r2b.json"), encoding="utf-8"))
b = json.load(open(os.path.join(R, "results_wt2_r2b2.json"), encoding="utf-8"))
allr = a + b
def get(arm, seed):
    for r in allr:
        if r["arm"] == arm and r["seed"] == seed:
            return r
ctl = [get("gla_pm2", 0), get("gla_pm2", 1)]
exp = [get("gla_cgl", 0), get("gla_cgl", 1)]
cf = [r["history"][-1]["val_ppl"] for r in ctl]; ef = [r["history"][-1]["val_ppl"] for r in exp]
cb = [min(h["val_ppl"] for h in r["history"]) for r in ctl]; eb = [min(h["val_ppl"] for h in r["history"]) for r in exp]
print("control finals", [round(v,3) for v in cf], "mean", round(st.mean(cf),4), "sd", round(st.stdev(cf),4))
print("cgl     finals", [round(v,3) for v in ef], "mean", round(st.mean(ef),4), "sd", round(st.stdev(ef),4))
print("per-seed rel improvement %:", [round((c-e)/c*100,2) for c,e in zip(cf,ef)])
print("mean rel improvement %:", round((st.mean(cf)-st.mean(ef))/st.mean(cf)*100,2))
print("control bests", [round(v,3) for v in cb], "cgl bests", [round(v,3) for v in eb])
print("wall ratio per seed:", [round(e["elapsed_s"]/c["elapsed_s"],2) for c,e in zip(ctl,exp)], "mean:", round(st.mean([e["elapsed_s"] for e in exp])/st.mean([c["elapsed_s"] for c in ctl]),2))
print("param ratio:", round(exp[0]["params"]/ctl[0]["params"],4))
print("curves control s0:", [round(h["val_ppl"],3) for h in ctl[0]["history"]])
print("curves control s1:", [round(h["val_ppl"],3) for h in ctl[1]["history"]])
print("curves cgl s0:", [round(h["val_ppl"],3) for h in exp[0]["history"]])
print("curves cgl s1:", [round(h["val_ppl"],3) for h in exp[1]["history"]])
