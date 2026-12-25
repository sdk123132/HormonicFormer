import json, os, statistics as st
R = os.path.join(os.path.dirname(__file__), "runs")
eqc = json.load(open(os.path.join(R, "results_wt2_eqc.json"), encoding="utf-8"))
b1 = json.load(open(os.path.join(R, "results_wt2_r2b.json"), encoding="utf-8"))
b2 = json.load(open(os.path.join(R, "results_wt2_r2b2.json"), encoding="utf-8"))
cgl = sorted([r for r in (b1 + b2) if r["arm"] == "gla_cgl"], key=lambda r: r["seed"])
ctl = sorted(eqc, key=lambda r: r["seed"])
assert [r["seed"] for r in cgl] == [0, 1], [r["seed"] for r in cgl]
cf = [r["history"][-1]["val_ppl"] for r in ctl]; ctf = [r["history"][-1]["val_ppl"] for r in cgl]
print("cgl finals", [round(v,3) for v in ctf], "mean", round(st.mean(ctf),3), "elapsed", [r["elapsed_s"] for r in cgl], "mean", round(st.mean([r["elapsed_s"] for r in cgl]),1))
print("ctl@13000 finals", [round(v,3) for v in cf], "mean", round(st.mean(cf),3), "elapsed", [r["elapsed_s"] for r in ctl], "mean", round(st.mean([r["elapsed_s"] for r in ctl]),1))
print("control better than cgl (final) %:", round((st.mean(ctf)-st.mean(cf))/st.mean(ctf)*100,2))
print("elapsed ratio ctl/cgl:", round(st.mean([r["elapsed_s"] for r in ctl])/st.mean([r["elapsed_s"] for r in cgl]),2))
T = st.mean([r["elapsed_s"] for r in cgl])
vals = []
for r in ctl:
    pts = [(h["elapsed"], h["val_ppl"]) for h in r["history"]]
    v = None
    for i in range(1, len(pts)):
        if pts[i][0] >= T:
            t0, v0 = pts[i-1]; t1, v1 = pts[i]
            v = v0 + (v1 - v0) * (T - t0) / (t1 - t0); break
    if v is None: v = pts[-1][1]
    vals.append(v); print("seed", r["seed"], "val at", round(T,0), "s:", round(v,3))
print("control mean val at equal wall-clock:", round(st.mean(vals),3), "vs cgl", round(st.mean(ctf),3))
