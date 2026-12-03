"""
AI312 Computational Intelligence - Assignment (4) Mini project, Task (2) Optimization
Student: Amgad Hassan                                                        (version 2)

System    : Mamdani fuzzy employee-performance evaluator (3 inputs -> 1 score,
            27 rules, centroid defuzzification).
Optimised : centres and widths of the 9 Gaussian INPUT membership functions (18 real numbers).
Algorithms: GA, PSO and ACO_R (continuous ACO), all written from scratch with numpy, plus a
            uniform random-search baseline. Same objective, bounds, budget and seeds for all.
Extras    : hold-out evaluation, exact sign-flip permutation tests, population-diversity curves,
            a 6000-evaluation run and a 24-parameter run (output membership functions also tuned).

Requirements: python 3, numpy, matplotlib.     Run:  python fuzzy_optimization_v2.py
Outputs    : cache/ (resume files), results.json, results_table.csv, pvalues.csv,
            figures in ./figs/
"""
import os, time, json, itertools, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figs", exist_ok=True)

# ---------------------------------------------------------------- fuzzy system
RANGES = np.array([30.0, 100.0, 50.0])          # experience (yrs), training (hrs), projects
Y = np.linspace(0, 100, 101)                    # output universe: performance score
OUT_C0 = np.array([0.0, 50.0, 100.0])           # default output MFs (poor, average, excellent)
OUT_S0 = np.array([20.0, 15.0, 20.0])

# 27 rules = every (experience, training, projects) combination of low/medium/high, AND = min.
# Consequent: sum of level indices 0-1 -> poor, 2-4 -> average, 5-6 -> excellent.
RULES = [(i, j, k) for i in range(3) for j in range(3) for k in range(3)]
CONSEQ = np.array([0 if sum(r) <= 1 else (1 if sum(r) <= 4 else 2) for r in RULES])
RI = np.array(RULES)

# Training grid (6x6x6 = 216 points) used by the optimisers.
G = np.stack(np.meshgrid(*[np.linspace(0, r, 6) for r in RANGES], indexing="ij"),
             -1).reshape(-1, 3)

def target(x):
    """Synthetic reference score (stand-in for expert assessments): smooth, non-linear, 15..85."""
    u = x / RANGES
    s = 0.40 * u[:, 0] + 0.30 * u[:, 1] + 0.30 * u[:, 2]
    return 15.0 + 70.0 * s ** 1.3

T = target(G)

# Independent hold-out set, never used by any optimiser: offset 9x9x9 grid (729 points)
# plus 500 uniform random points (fixed seed).
_off = np.stack(np.meshgrid(*[np.linspace(0.05 * r, 0.95 * r, 9) for r in RANGES],
                            indexing="ij"), -1).reshape(-1, 3)
_rnd = np.random.default_rng(12345).uniform(0, RANGES, (500, 3))
GT = np.vstack([_off, _rnd])
TT = target(GT)

def _sorted_pairs(c, s):
    """Sort centres ascending and apply the SAME permutation to the widths (low<medium<high)."""
    idx = np.argsort(c, axis=-1)
    return np.take_along_axis(c, idx, -1), np.take_along_axis(s, idx, -1)

def decode(p):
    """Parameter vector -> input centres (3,3), input widths (3,3), output centres/widths."""
    c, s = _sorted_pairs(p[:9].reshape(3, 3), p[9:18].reshape(3, 3))
    if len(p) == 24:                                   # extended vector also tunes output MFs
        oc, os_ = _sorted_pairs(p[18:21], p[21:24])
    else:
        oc, os_ = OUT_C0, OUT_S0
    return c, s, oc, os_

def fuzzy_eval(p, X):
    """Mamdani inference (min implication, max aggregation) with centroid defuzzification."""
    c, s, oc, os_ = decode(p)
    out_mf = np.exp(-0.5 * ((Y[None, :] - oc[:, None]) / os_[:, None]) ** 2)       # (3,101)
    mu = np.stack([np.exp(-0.5 * ((X[:, v:v + 1] - c[v][None, :]) / s[v][None, :]) ** 2)
                   for v in range(3)], 1)                                         # (N,3,3)
    fire = np.minimum(np.minimum(mu[:, 0, RI[:, 0]], mu[:, 1, RI[:, 1]]), mu[:, 2, RI[:, 2]])
    agg = np.zeros((X.shape[0], Y.size))
    for t in range(3):
        f = fire[:, CONSEQ == t].max(1)
        agg = np.maximum(agg, np.minimum(f[:, None], out_mf[t][None, :]))
    den = np.maximum(agg.sum(1), 1e-9)
    return (agg * Y[None, :]).sum(1) / den

def mse(p, X, Tg):
    return float(np.mean((fuzzy_eval(p, X) - Tg) ** 2))

def objective(p):
    """Objective (minimise): MSE between fuzzy output and target over the training grid."""
    return mse(p, G, T)

def test_mse(p, lo, hi):
    return mse(np.clip(p, lo, hi), GT, TT)

# Search space. Input centres in the input range, widths in [5%, 50%] of the range.
LO18 = np.concatenate([np.repeat(np.zeros(3), 3), np.repeat(0.05 * RANGES, 3)])
HI18 = np.concatenate([np.repeat(RANGES, 3), np.repeat(0.50 * RANGES, 3)])
LO24 = np.concatenate([LO18, np.zeros(3), np.full(3, 5.0)])      # + output centres, widths
HI24 = np.concatenate([HI18, np.full(3, 100.0), np.full(3, 50.0)])
POP = 30
SEEDS = list(range(10))

# Hand-designed starting point (as in Task 1): low/medium/high at 0, mid-range, max.
BASE = np.concatenate([np.concatenate([[0, r / 2, r] for r in RANGES]),
                       np.concatenate([[r / 6] * 3 for r in RANGES])])

class Counter:
    """Objective wrapper: counts evaluations, enforces the budget, tracks best-so-far."""
    def __init__(self, lo, hi, budget):
        self.lo, self.hi, self.budget, self.d = lo, hi, budget, len(lo)
        self.n, self.best, self.hist, self.div = 0, np.inf, [], []
    def __call__(self, p):
        if self.n >= self.budget:
            raise RuntimeError("evaluation budget exceeded")
        p = np.clip(p, self.lo, self.hi)
        v = objective(p)
        self.n += 1
        if v < self.best:
            self.best, self.bp = v, p.copy()
        self.hist.append(self.best)
        return v
    def record_diversity(self, pop):
        """Mean pairwise distance of the population, in bound-normalised units / sqrt(d)."""
        z = (np.asarray(pop) - self.lo) / (self.hi - self.lo)
        dd = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(-1))
        k = len(z)
        self.div.append((self.n, dd.sum() / (k * (k - 1)) / np.sqrt(self.d)))

# ----------------------------------------------------------------- algorithms
def ga(f, rng):
    """Real-coded GA: elitism(1), tournament(3), BLX-0.3 crossover (0.9), gaussian
    mutation (0.1 per gene)."""
    pop = rng.uniform(f.lo, f.hi, (POP, f.d))
    fit = np.array([f(x) for x in pop])
    f.record_diversity(pop)
    while f.n < f.budget:                  # last generation is partial so the total is exact
        n_off = min(POP - 1, f.budget - f.n)
        new = [pop[fit.argmin()].copy()]   # elite carried over without re-evaluation
        for _ in range(n_off):
            a = [min(rng.integers(0, len(pop), 3), key=lambda i: fit[i]) for _ in range(2)]
            p1, p2 = pop[a[0]], pop[a[1]]
            if rng.random() < 0.9:
                lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
                d = hi - lo
                ch = rng.uniform(lo - 0.3 * d, hi + 0.3 * d)
            else:
                ch = p1.copy()
            m = rng.random(f.d) < 0.1
            ch = ch + m * rng.normal(0, 0.1 * (f.hi - f.lo))
            new.append(np.clip(ch, f.lo, f.hi))
        efit = [f(x) for x in new[1:]]
        pop = np.array(new)
        fit = np.concatenate([[fit.min()], efit])
        f.record_diversity(pop)

def pso(f, rng, w=0.72, c1=1.49, c2=1.49):
    """Global-best PSO, 30 particles, velocity clamped to 20% of the range."""
    x = rng.uniform(f.lo, f.hi, (POP, f.d))
    v = np.zeros((POP, f.d))
    fx = np.array([f(p) for p in x])
    pb, pf = x.copy(), fx.copy()
    g = pb[pf.argmin()].copy()
    f.record_diversity(x)
    vmax = 0.2 * (f.hi - f.lo)
    while f.n + POP <= f.budget:
        r1, r2 = rng.random((POP, f.d)), rng.random((POP, f.d))
        v = np.clip(w * v + c1 * r1 * (pb - x) + c2 * r2 * (g - x), -vmax, vmax)
        x = np.clip(x + v, f.lo, f.hi)
        fx = np.array([f(p) for p in x])
        imp = fx < pf
        pb[imp], pf[imp] = x[imp], fx[imp]
        g = pb[pf.argmin()].copy()
        f.record_diversity(x)

def aco(f, rng, K=30, M=30, q=0.3, xi=0.85):
    """ACO_R (Socha & Dorigo 2008): archive of K ranked solutions acts as the pheromone table."""
    arc = rng.uniform(f.lo, f.hi, (K, f.d))
    fit = np.array([f(x) for x in arc])
    o = fit.argsort()
    arc, fit = arc[o], fit[o]
    f.record_diversity(arc)
    ranks = np.arange(K)
    wts = np.exp(-ranks ** 2 / (2 * (q * K) ** 2))
    pr = wts / wts.sum()
    while f.n + M <= f.budget:
        ants = np.empty((M, f.d))
        for a in range(M):
            l = rng.choice(K, p=pr)                                  # guiding solution
            sig = xi * np.abs(arc - arc[l]).sum(0) / (K - 1)          # per-dimension spread
            ants[a] = np.clip(rng.normal(arc[l], sig + 1e-12), f.lo, f.hi)
        af = np.array([f(x) for x in ants])
        allx, allf = np.vstack([arc, ants]), np.concatenate([fit, af])
        o = allf.argsort()[:K]                                       # pheromone (archive) update
        arc, fit = allx[o], allf[o]
        f.record_diversity(arc)

def random_search(f, rng):
    """Baseline: uniform random sampling, one evaluation at a time, same budget."""
    while f.n < f.budget:
        f(rng.uniform(f.lo, f.hi))

ALGOS = {"GA": ga, "PSO": pso, "ACO": aco}
ALL = {**ALGOS, "Random": random_search}

def run_all(methods, lo, hi, budget, label):
    """Run every method for 10 seeds. Finished (label, method) blocks are cached in ./cache/
    so an interrupted run resumes; delete ./cache to recompute everything from scratch."""
    out = {}
    os.makedirs("cache", exist_ok=True)
    for name in methods:
        cf = "cache/%s_%s.pkl" % (label.replace("/", "_"), name)
        if os.path.exists(cf):
            out[name] = pickle.load(open(cf, "rb"))
            print("(cached) %s %s" % (label, name), flush=True)
            continue
        rec = dict(curves=[], bests=[], tests=[], times=[], params=[], div=[])
        for s in SEEDS:
            f = Counter(lo, hi, budget)
            rng = np.random.default_rng(s)
            t0 = time.time()
            ALL[name](f, rng)
            rec["times"].append(time.time() - t0)
            assert f.n == budget, (name, f.n)
            rec["curves"].append(f.hist)
            rec["bests"].append(f.best)
            rec["tests"].append(test_mse(f.bp, lo, hi))
            rec["params"].append(f.bp.tolist())
            rec["div"].append(f.div)
        out[name] = {k: np.array(v, dtype=object if k == "div" else float) if k != "div" else v
                     for k, v in rec.items()}
        pickle.dump(out[name], open(cf, "wb"))
        b = out[name]["bests"]
        print("%-10s %-7s mean %.4f best %.4f std %.4f  hold-out mean %.4f" %
              (label, name, b.mean(), b.min(), b.std(), out[name]["tests"].mean()), flush=True)
    return out

def signflip_p(a, b):
    """Exact two-sided paired sign-flip permutation test on the mean difference (2^n flips)."""
    d = np.asarray(a) - np.asarray(b)
    signs = np.array(list(itertools.product([1, -1], repeat=len(d))))
    stat = abs(d.mean())
    perm = np.abs((signs * d).mean(1))
    return float((perm >= stat - 1e-12).mean())

def main():
    base_tr, base_te = objective(BASE), test_mse(BASE, LO18, HI18)
    print("Baseline hand-designed MFs: train MSE %.4f, hold-out MSE %.4f" % (base_tr, base_te))
    R3 = run_all(list(ALL), LO18, HI18, 3000, "3000/18p")
    R6 = run_all(list(ALL), LO18, HI18, 6000, "6000/18p")
    RX = run_all(list(ALGOS), LO24, HI24, 3000, "3000/24p")

    # ---- save raw results
    def pack(R):
        return {n: dict(best=r["bests"].tolist(), test=r["tests"].tolist(),
                        time=r["times"].tolist(), params=r["params"].tolist())
                for n, r in R.items()}
    json.dump(dict(baseline_train=base_tr, baseline_test=base_te, base_params=BASE.tolist(),
                   r3000=pack(R3), r6000=pack(R6), ext3000=pack(RX)),
              open("results.json", "w"), indent=1)

    # ---- tables
    def table(R, fn):
        with open(fn, "w") as fh:
            fh.write("Method,Mean MSE,Best MSE,Worst MSE,Std,Median,Mean runtime (s),"
                     "Runtime std (s),Hold-out mean,Hold-out std,"
                     "Hold-out of best-train run\n")
            for n, r in R.items():
                b = r["bests"]
                fh.write("%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.4f,%.4f,%.4f\n" % (
                    n, b.mean(), b.min(), b.max(), b.std(), np.median(b),
                    r["times"].mean(), r["times"].std(), r["tests"].mean(),
                    r["tests"].std(), r["tests"][b.argmin()]))
    table(R3, "results_table.csv")
    table(R6, "results_table_6000.csv")
    table(RX, "results_table_ext24.csv")
    with open("pvalues.csv", "w") as fh:
        fh.write("Comparison,Budget,mean diff (first - second),p-value\n")
        for tag, R in [("3000", R3), ("6000", R6)]:
            for a, b in itertools.combinations(list(R), 2):
                dm = (R[a]["bests"] - R[b]["bests"]).mean()
                fh.write("%s vs %s,%s,%.4f,%.4f\n" % (
                    a, b, tag, dm, signflip_p(R[a]["bests"], R[b]["bests"])))
        for a in ALGOS:
            dm = (R3[a]["bests"] - RX[a]["bests"]).mean()
            fh.write("%s 18p vs 24p,3000,%.4f,%.4f\n" % (
                a, dm, signflip_p(R3[a]["bests"], RX[a]["bests"])))
    for fn in ["results_table.csv", "pvalues.csv"]:
        print(open(fn).read())

    # ---- figures
    col = {"GA": "tab:blue", "PSO": "tab:red", "ACO": "tab:green", "Random": "tab:gray"}
    x = np.arange(1, 3001)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for n, r in R3.items():
        m, sd = r["curves"].mean(0), r["curves"].std(0)
        ax.plot(x, m, color=col[n], label=n, lw=2)
        ax.fill_between(x, np.maximum(m - sd, 1e-6), m + sd, color=col[n], alpha=.15)
    ax.axhline(base_tr, color="k", ls="--", label="Baseline (hand-designed)")
    ax.set_yscale("log"); ax.set_xlabel("Function evaluations")
    ax.set_ylabel("Best training MSE so far (log)")
    ax.set_title("Convergence: mean of 10 runs (band = +/-1 std)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig("figs/convergence_comparison.png", dpi=200); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for a, n in zip(axs, ALGOS):
        for c in R3[n]["curves"]:
            a.plot(x, c, color=col[n], alpha=.4, lw=1)
        a.plot(x, R3[n]["curves"].mean(0), color="k", lw=2, label="mean"); a.set_yscale("log")
        a.set_title(n + " - all 10 runs"); a.set_xlabel("Function evaluations")
        a.grid(alpha=.3); a.legend()
    axs[0].set_ylabel("Best training MSE so far")
    fig.tight_layout(); fig.savefig("figs/convergence_per_algorithm.png", dpi=200); plt.close(fig)

    names = list(R3)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    try:
        bp = axs[0].boxplot([R3[n]["bests"] for n in names], tick_labels=names, patch_artist=True)
    except TypeError:                                       # older matplotlib
        bp = axs[0].boxplot([R3[n]["bests"] for n in names], labels=names, patch_artist=True)
    for p, n in zip(bp["boxes"], names):
        p.set_facecolor(col[n]); p.set_alpha(.5)
    axs[0].axhline(base_tr, color="k", ls="--"); axs[0].set_yscale("log")
    axs[0].set_ylabel("Final training MSE"); axs[0].set_title("Final MSE over 10 runs")
    axs[1].bar(names, [R3[n]["times"].mean() for n in names],
               yerr=[R3[n]["times"].std() for n in names], capsize=4,
               color=[col[n] for n in names], alpha=.7)
    axs[1].set_ylabel("Runtime per run (s), mean +/- std"); axs[1].set_title("Runtime")
    fig.tight_layout(); fig.savefig("figs/boxplot_runtime.png", dpi=200); plt.close(fig)

    # diversity (mean over seeds, versus evaluations)
    fig, ax = plt.subplots(figsize=(7, 4))
    for n in ALGOS:
        ev = np.array([e for e, _ in R3[n]["div"][0]])
        dv = np.mean([[d for _, d in run] for run in R3[n]["div"]], 0)
        ax.plot(ev, dv, color=col[n], lw=2, label=n)
    ax.set_xlabel("Function evaluations"); ax.set_ylabel("Mean pairwise distance (normalised)")
    ax.set_title("Population / swarm / archive diversity (mean of 10 runs)")
    ax.set_yscale("log"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig("figs/diversity.png", dpi=200); plt.close(fig)

    # membership functions: baseline + best run of each algorithm
    best = {n: np.array(R3[n]["params"][int(R3[n]["bests"].argmin())]) for n in ALGOS}
    labs = [("Baseline (hand-designed)", BASE)] + [("%s best run" % n, best[n]) for n in ALGOS]
    vn = ["Experience (years)", "Training (hours)", "Projects"]
    fig, axs = plt.subplots(4, 3, figsize=(12, 10))
    for row, (lab, p) in enumerate(labs):
        c, s, _, _ = decode(p)
        for v in range(3):
            xs = np.linspace(0, RANGES[v], 300)
            for t, tn in enumerate(["low", "medium", "high"]):
                axs[row, v].plot(xs, np.exp(-0.5 * ((xs - c[v][t]) / s[v][t]) ** 2), label=tn)
            axs[row, v].set_title("%s - %s" % (vn[v], lab), fontsize=9)
        axs[row, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("figs/membership_functions_before_after.png", dpi=170); plt.close(fig)

    e, t_ = np.meshgrid(np.linspace(0, 30, 30), np.linspace(0, 100, 30), indexing="ij")
    Xg = np.stack([e.ravel(), t_.ravel(), np.full(e.size, 25.)], 1)
    panels = [("Target surface", target(Xg)), ("Baseline", fuzzy_eval(BASE, Xg))] + \
             [("Optimised (%s best run)" % n, fuzzy_eval(best[n], Xg)) for n in ALGOS]
    fig = plt.figure(figsize=(12, 7.2))
    for i, (ttl, z) in enumerate(panels):
        ax = fig.add_subplot(2, 3, i + 1, projection="3d")
        ax.plot_surface(e, t_, z.reshape(e.shape), cmap="viridis"); ax.set_zlim(0, 100)
        ax.set_xlabel("Exp", fontsize=8); ax.set_ylabel("Train", fontsize=8)
        ax.set_title(ttl, fontsize=10)
    fig.tight_layout(); fig.savefig("figs/surfaces.png", dpi=170); plt.close(fig)

    # 6000-evaluation and 24-parameter experiments
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for n in ALGOS:
        for R, ls, lab, ax_, xx in [(R3, "-", "3000", axs[0], x)]:
            pass
        axs[0].plot(np.arange(1, 6001), R6[n]["curves"].mean(0), color=col[n], label=n, lw=2)
        axs[1].plot(x, R3[n]["curves"].mean(0), color=col[n], ls="--", label=n + " (18 params)")
        axs[1].plot(x, RX[n]["curves"].mean(0), color=col[n], lw=2, label=n + " (24 params)")
    axs[0].plot(np.arange(1, 6001), R6["Random"]["curves"].mean(0), color="gray",
                label="Random", lw=2)
    titles = ["Budget 6000 (18 parameters)", "Input MFs only vs input + output MFs"]
    for a, ttl in zip(axs, titles):
        a.set_yscale("log"); a.set_xlabel("Function evaluations"); a.set_title(ttl)
        a.grid(alpha=.3)
        a.legend(fontsize=7)
    axs[0].set_ylabel("Best training MSE so far (mean of 10 runs)")
    fig.tight_layout(); fig.savefig("figs/budget6000_and_ext24.png", dpi=200); plt.close(fig)

    json.dump({"best_params": {n: best[n].tolist() for n in ALGOS}, "baseline": BASE.tolist()},
              open("best_params.json", "w"), indent=1)

if __name__ == "__main__":
    main()
