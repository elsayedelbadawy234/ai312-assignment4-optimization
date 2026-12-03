"""Builds precomputed.json (the report's 3000-evaluation, 10-seed results) using the exact code
in fuzzy_optimization.py. The Streamlit app reads this file for its instant first paint."""
import json, numpy as np
import fuzzy_optimization as F

R = F.run_all(list(F.ALL), F.LO18, F.HI18, 3000, "3000/18p")
out = {"baseline_train": F.objective(F.BASE), "baseline_test": F.test_mse(F.BASE, F.LO18, F.HI18),
       "budget": 3000, "seeds": F.SEEDS, "methods": {}}
for n, r in R.items():
    c = r["curves"]
    out["methods"][n] = dict(
        best=r["bests"].tolist(), test=r["tests"].tolist(), time=r["times"].tolist(),
        params=r["params"].tolist(),
        curve_mean=c.mean(0)[::10].tolist(), curve_std=c.std(0)[::10].tolist())
json.dump(out, open("precomputed.json", "w"))
for n, m in out["methods"].items():
    print(n, np.mean(m["best"]), np.mean(m["test"]))
