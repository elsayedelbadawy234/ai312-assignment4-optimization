"""Streamlit app: fuzzy employee-performance evaluator tuned by GA, PSO and ACOR.
All optimisers, the fuzzy system and the objective come from fuzzy_optimization.py (the
code behind the report); nothing is re-implemented here."""
import json, time, os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import fuzzy_optimization as F

st.set_page_config(page_title="Fuzzy MF Optimisation | AI312", page_icon="🧠", layout="wide")

NAMES = {"GA": "GA", "PSO": "PSO", "ACO": "ACOR", "Random": "Random search"}
COL = {"GA": "#4F8CFF", "PSO": "#FF5C6C", "ACO": "#3DDC97", "Random": "#9AA3B2"}
VARS = ["Experience (years)", "Training (hours)", "Projects"]
LEVEL_COL = ["#FFB454", "#4F8CFF", "#3DDC97"]

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
h1 {font-weight: 750; letter-spacing: -0.5px;}
.hero {padding: 1.4rem 1.6rem; border-radius: 16px; border: 1px solid #263045;
       background: linear-gradient(135deg,#16203a 0%,#0E1117 70%); margin-bottom: 1rem;}
.hero p {color:#AEB8CC; margin:.3rem 0 0 0; font-size:1.02rem;}
.kpi {padding: 1rem 1.1rem; border-radius: 14px; border: 1px solid #263045; background:#161B26;}
.kpi .l {color:#8FA0BD; font-size:.8rem; text-transform:uppercase; letter-spacing:.06em;}
.kpi .v {font-size:1.9rem; font-weight:700; line-height:1.2;}
.kpi .s {color:#8FA0BD; font-size:.8rem;}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load_pre():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "precomputed.json")) as fh:
        return json.load(fh)


PRE = load_pre()


def layout(fig, h=420, **kw):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", height=h,
                      margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.2), **kw)
    return fig


def kpi(col, label, value, sub, color="#E6EAF2"):
    col.markdown('<div class="kpi"><div class="l">%s</div><div class="v" style="color:%s">%s</div>'
                 '<div class="s">%s</div></div>' % (label, color, value, sub), unsafe_allow_html=True)


# ---------------------------------------------------------------- live optimisation
def run_live(methods, budget, n_runs, bar, status):
    res = {m: dict(hist=[], best=[], test=[], time=[], params=[]) for m in methods}
    total, done = len(methods) * n_runs, 0
    for m in methods:
        for s in F.SEEDS[:n_runs]:
            status.write("Running **%s**, seed %d ..." % (NAMES[m], s))
            f = F.Counter(F.LO18, F.HI18, budget)
            t0 = time.time()
            F.ALL[m](f, np.random.default_rng(s))
            r = res[m]
            r["time"].append(time.time() - t0)
            r["hist"].append(f.hist)
            r["best"].append(f.best)
            r["test"].append(F.test_mse(f.bp, F.LO18, F.HI18))
            r["params"].append(f.bp.tolist())
            done += 1
            bar.progress(done / total, text="%d / %d runs finished" % (done, total))
    return dict(res=res, budget=budget, n_runs=n_runs)


# ---------------------------------------------------------------- figures
def fig_mfs(params, title):
    c, s, _, _ = F.decode(np.asarray(params))
    cb, sb, _, _ = F.decode(F.BASE)
    fig = make_subplots(rows=1, cols=3, subplot_titles=VARS)
    for v in range(3):
        xs = np.linspace(0, F.RANGES[v], 300)
        for t, tn in enumerate(["low", "medium", "high"]):
            fig.add_trace(go.Scatter(x=xs, y=np.exp(-0.5 * ((xs - cb[v][t]) / sb[v][t]) ** 2),
                          mode="lines", line=dict(color=LEVEL_COL[t], dash="dot", width=1.5),
                          opacity=.6, name="%s (baseline)" % tn, legendgroup="b" + tn,
                          showlegend=(v == 0)), 1, v + 1)
            fig.add_trace(go.Scatter(x=xs, y=np.exp(-0.5 * ((xs - c[v][t]) / s[v][t]) ** 2),
                          mode="lines", line=dict(color=LEVEL_COL[t], width=3),
                          name="%s (optimised)" % tn, legendgroup="o" + tn,
                          showlegend=(v == 0)), 1, v + 1)
    fig.update_yaxes(title_text="membership", range=[0, 1.05])
    fig.update_layout(title=title)
    return layout(fig, 380)


@st.cache_data
def surf_grid(proj):
    e, t = np.meshgrid(np.linspace(0, 30, 30), np.linspace(0, 100, 30), indexing="ij")
    X = np.stack([e.ravel(), t.ravel(), np.full(e.size, float(proj))], 1)
    return e, t, X


def fig_surfaces(params, proj, label):
    e, t, X = surf_grid(proj)
    zs = [("Target surface", F.target(X)), ("Hand-designed baseline", F.fuzzy_eval(F.BASE, X)),
          ("Optimised (%s)" % label, F.fuzzy_eval(np.asarray(params), X))]
    fig = make_subplots(rows=1, cols=3, specs=[[{"type": "surface"}] * 3],
                        subplot_titles=[z[0] for z in zs], horizontal_spacing=0.01)
    for i, (_, z) in enumerate(zs):
        fig.add_trace(go.Surface(x=e, y=t, z=z.reshape(e.shape), colorscale="Viridis",
                                 cmin=0, cmax=100, showscale=False), 1, i + 1)
    scene = dict(xaxis_title="Exp", yaxis_title="Train", zaxis=dict(range=[0, 100], title="Score"),
                 camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9)))
    fig.update_layout(scene=scene, scene2=scene, scene3=scene)
    return layout(fig, 430)


def results_table(res):
    rows = []
    for m, r in res.items():
        b, te = np.array(r["best"]), np.array(r["test"])
        rows.append({"Method": NAMES[m], "Runs": len(b), "Mean MSE": b.mean(), "Best MSE": b.min(),
                     "Worst MSE": b.max(), "Std": b.std(), "Median": np.median(b),
                     "Hold-out mean": te.mean(), "Runtime / run (s)": np.mean(r["time"])})
    return pd.DataFrame(rows).set_index("Method")


# ---------------------------------------------------------------- header
st.markdown("""<div class="hero"><h1 style="margin:0">Optimising a Fuzzy Performance Evaluator</h1>
<p>A Mamdani fuzzy system scores employees from <b>experience</b>, <b>training</b> and
<b>projects</b> (27 rules). Three metaheuristics, a genetic algorithm (GA), particle swarm
(PSO) and continuous ant colony (ACOR), tune the <b>18 numbers</b> that shape its nine Gaussian
membership functions so the output matches a target surface with minimum MSE.</p></div>""",
            unsafe_allow_html=True)
st.caption("AI312 Computational Intelligence | Assignment 4, Task 2 | Amgad Hassan")

M = PRE["methods"]
mean = {k: float(np.mean(v["best"])) for k, v in M.items()}
c = st.columns(5)
kpi(c[0], "GA", "%.2f" % mean["GA"], "mean MSE, 10 runs", COL["GA"])
kpi(c[1], "ACOR", "%.2f" % mean["ACO"], "mean MSE, 10 runs", COL["ACO"])
kpi(c[2], "PSO", "%.2f" % mean["PSO"], "mean MSE, 10 runs", COL["PSO"])
kpi(c[3], "Random search", "%.2f" % mean["Random"], "same budget and seeds", COL["Random"])
kpi(c[4], "Hand-designed", "%.2f" % PRE["baseline_train"],
    "GA cuts MSE by %.0f%%" % (100 * (1 - mean["GA"] / PRE["baseline_train"])))
st.caption("Headline numbers: %d evaluations per run, seeds 0-9, computed by the code in this "
           "repository (precomputed.json, built by build_precomputed.py)." % PRE["budget"])

tab_sys, tab_run, tab_cmp, tab_surf = st.tabs(
    ["🧩 System", "▶️ Run optimiser", "📊 Report comparison", "🌐 Surfaces"])

# ---------------------------------------------------------------- system tab
with tab_sys:
    l, r = st.columns([3, 2])
    with l:
        st.subheader("System schematic")
        st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent"; nodesep=0.35;
 node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11,
       color="#35415a", fillcolor="#161B26", fontcolor="#E6EAF2"];
 edge [color="#8FA0BD", fontcolor="#8FA0BD", fontname="Helvetica", fontsize=10];
 e [label="Experience\\n0-30 yrs"]; t [label="Training\\n0-100 hrs"]; p [label="Projects\\n0-50"];
 f [label="Fuzzification\\n3 Gaussian MFs per input\\nlow / medium / high"];
 r [label="27 rules\\nAND = min"]; a [label="Aggregation\\nmax of clipped outputs"];
 d [label="Centroid\\ndefuzzification"]; o [label="Performance\\nscore 0-100", fillcolor="#1d3b6e"];
 e -> f; t -> f; p -> f; f -> r -> a -> d -> o;
 opt [label="GA / PSO / ACOR\\nsearch 18 parameters\\n(9 centres + 9 widths)", fillcolor="#2a3b2f"];
 loss [label="MSE vs target\\n216-point grid", fillcolor="#3b2a2f"];
 o -> loss [label="output"]; loss -> opt [label="fitness"]; opt -> f [label="new MFs", style=dashed];
}""")
    with r:
        st.subheader("How it works")
        st.markdown("""
- **Solution:** 18 real numbers, the centre and width of each of the 9 input Gaussians.
  Centres are sorted so low < medium < high.
- **Objective:** MSE between the fuzzy output and a target surface on a 6x6x6 grid (216 points).
- **Hold-out:** 1,229 unseen points, never used by an optimiser, check for overfitting.
- **Fair comparison:** same objective, bounds, evaluation budget and seeds for every method.
- **GA:** tournament selection, BLX-0.3 crossover, Gaussian mutation, 1 elite.
- **PSO:** 30 particles, inertia 0.72, c1 = c2 = 1.49.
- **ACOR:** archive of 30 ranked solutions acts as the pheromone table; ants sample Gaussians.
""")
    st.subheader("Hand-designed baseline membership functions")
    st.plotly_chart(fig_mfs(F.BASE, "Hand-designed baseline (dotted and solid are identical until you run an optimiser)"),
                    width="stretch")

# ---------------------------------------------------------------- run tab
with tab_run:
    st.subheader("Run the optimisers live")
    a, b, c3 = st.columns([2, 1, 1])
    methods = a.multiselect("Algorithms", list(NAMES), default=["GA", "PSO", "ACO"],
                            format_func=lambda k: NAMES[k])
    budget = b.select_slider("Evaluation budget", options=[300, 600, 1000, 1500, 2000, 3000, 4500, 6000],
                             value=1500)
    n_runs = c3.slider("Runs (seeds 0..n-1)", 1, 10, 3)
    est = len(methods) * n_runs * budget / 3000.0 * 1.1
    st.caption("Estimated time on this server: about %d seconds. With budget 3000 and 10 runs the "
               "numbers reproduce the report exactly." % max(1, est))
    go_btn = st.button("Run optimisation", type="primary", disabled=not methods)
    if go_btn:
        bar = st.progress(0.0, text="Starting ...")
        with st.status("Optimising ...", expanded=True) as status:
            st.session_state["live"] = run_live(methods, budget, n_runs, bar, status)
            status.update(label="Done", state="complete", expanded=False)
        bar.empty()
    live = st.session_state.get("live")
    if live is None:
        st.info("Pick settings and press **Run optimisation**. Until then the Report comparison "
                "tab shows the full 10-run results.")
    else:
        res = live["res"]
        st.markdown("#### Results (budget %d, %d runs)" % (live["budget"], live["n_runs"]))
        tbl = results_table(res)
        st.dataframe(tbl.style.format("{:.3f}", subset=[c_ for c_ in tbl.columns if c_ != "Runs"])
                     .highlight_min(subset=["Mean MSE"], color="#1d4a35"), width="stretch")
        st.caption("Hand-designed baseline MSE: %.2f. Lower is better." % PRE["baseline_train"])
        fig = go.Figure()
        for m, r in res.items():
            H = np.array(r["hist"])
            x = np.arange(1, H.shape[1] + 1)
            mu, sd = H.mean(0), H.std(0)
            fig.add_trace(go.Scatter(x=x, y=mu + sd, line=dict(width=0), showlegend=False,
                                     hoverinfo="skip", legendgroup=m))
            fig.add_trace(go.Scatter(x=x, y=np.maximum(mu - sd, 1e-3), fill="tonexty",
                                     fillcolor="rgba(%d,%d,%d,0.15)" % tuple(
                                         int(COL[m][i:i + 2], 16) for i in (1, 3, 5)),
                                     line=dict(width=0), showlegend=False, hoverinfo="skip",
                                     legendgroup=m))
            fig.add_trace(go.Scatter(x=x, y=mu, name=NAMES[m], line=dict(color=COL[m], width=3),
                                     legendgroup=m))
        fig.add_hline(y=PRE["baseline_train"], line_dash="dash", line_color="#E6EAF2",
                      annotation_text="hand-designed baseline")
        fig.update_yaxes(type="log", title_text="best training MSE so far")
        fig.update_xaxes(title_text="function evaluations")
        fig.update_layout(title="Convergence (mean of runs, band = ±1 std)")
        st.plotly_chart(layout(fig, 430), width="stretch")
        fb = go.Figure()
        for m, r in res.items():
            fb.add_trace(go.Box(y=r["best"], name=NAMES[m], marker_color=COL[m], boxpoints="all"))
        fb.update_layout(title="Final training MSE per run", yaxis_title="MSE", showlegend=False)
        st.plotly_chart(layout(fb, 340), width="stretch")
        opt_m = st.selectbox("Membership functions of the best run of", list(res),
                             format_func=lambda k: NAMES[k], index=0)
        i = int(np.argmin(res[opt_m]["best"]))
        st.plotly_chart(fig_mfs(res[opt_m]["params"][i], "Before (dotted) vs after (solid): %s best run, MSE %.3f"
                                % (NAMES[opt_m], res[opt_m]["best"][i])), width="stretch")
        with st.expander("Optimised parameters of that run"):
            c_, s_, _, _ = F.decode(np.array(res[opt_m]["params"][i]))
            st.dataframe(pd.DataFrame({"input": VARS * 1,
                         **{"%s centre" % n: c_[:, k] for k, n in enumerate(["low", "medium", "high"])},
                         **{"%s width" % n: s_[:, k] for k, n in enumerate(["low", "medium", "high"])}}).set_index("input").round(3))

# ---------------------------------------------------------------- comparison tab
with tab_cmp:
    st.subheader("Report results: 3000 evaluations, 10 seeds")
    rows = []
    for m, v in M.items():
        bb, tt = np.array(v["best"]), np.array(v["test"])
        rows.append({"Method": NAMES[m], "Mean MSE": bb.mean(), "Best": bb.min(), "Worst": bb.max(),
                     "Std": bb.std(), "Median": np.median(bb), "Hold-out mean": tt.mean(),
                     "Runtime / run (s)": np.mean(v["time"])})
    rows.append({"Method": "Hand-designed", "Mean MSE": PRE["baseline_train"],
                 "Hold-out mean": PRE["baseline_test"]})
    st.dataframe(pd.DataFrame(rows).set_index("Method").style.format("{:.3f}", na_rep="-"),
                 width="stretch")
    fig = go.Figure()
    x = np.arange(0, 3000, 10) + 1
    for m, v in M.items():
        mu, sd = np.array(v["curve_mean"]), np.array(v["curve_std"])
        fig.add_trace(go.Scatter(x=x, y=mu + sd, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=np.maximum(mu - sd, 1e-3), fill="tonexty",
                                 fillcolor="rgba(%d,%d,%d,0.15)" % tuple(int(COL[m][i:i + 2], 16) for i in (1, 3, 5)),
                                 line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=mu, name=NAMES[m], line=dict(color=COL[m], width=3)))
    fig.add_hline(y=PRE["baseline_train"], line_dash="dash", line_color="#E6EAF2",
                  annotation_text="hand-designed baseline")
    fig.update_yaxes(type="log", title_text="best training MSE so far")
    fig.update_xaxes(title_text="function evaluations")
    fig.update_layout(title="Convergence, mean of 10 runs")
    st.plotly_chart(layout(fig, 430), width="stretch")
    l, r = st.columns(2)
    with l:
        fb = go.Figure()
        for m, v in M.items():
            fb.add_trace(go.Box(y=v["best"], name=NAMES[m], marker_color=COL[m], boxpoints="all"))
        fb.update_layout(title="Final training MSE over 10 runs", showlegend=False, yaxis_title="MSE")
        st.plotly_chart(layout(fb, 360), width="stretch")
    with r:
        pr = []
        ks = ["GA", "PSO", "ACO"]
        for i_ in range(3):
            for j_ in range(i_ + 1, 3):
                a_, b_ = ks[i_], ks[j_]
                pr.append({"Comparison": "%s vs %s" % (NAMES[a_], NAMES[b_]),
                           "Mean diff": np.mean(M[a_]["best"]) - np.mean(M[b_]["best"]),
                           "p-value": F.signflip_p(M[a_]["best"], M[b_]["best"])})
        st.markdown("**Exact paired sign-flip permutation tests** (training MSE)")
        st.dataframe(pd.DataFrame(pr).set_index("Comparison").style.format("{:.4f}"),
                     width="stretch")
        st.markdown("GA reaches the lowest and most consistent error. PSO has the widest spread "
                    "(it can stall early). ACOR starts slowly and catches up. All three beat "
                    "random search and the hand-designed baseline by a wide margin. Hold-out "
                    "error is below training error for every method, so there is no overfitting.")

# ---------------------------------------------------------------- surfaces tab
with tab_surf:
    st.subheader("Target surface vs fitted surface")
    live = st.session_state.get("live")
    opts = {}
    for m, v in M.items():
        if m != "Random":
            opts["%s, report best run" % NAMES[m]] = v["params"][int(np.argmin(v["best"]))]
    if live:
        for m, r in live["res"].items():
            opts["%s, your live run (best)" % NAMES[m]] = r["params"][int(np.argmin(r["best"]))]
    ck = st.selectbox("Fitted parameters", list(opts), index=0)
    proj = st.slider("Projects (held fixed)", 0, 50, 25)
    st.plotly_chart(fig_surfaces(opts[ck], proj, ck.split(",")[0]), width="stretch")
    st.caption("Axes: experience (0-30), training (0-100), score (0-100). Drag to rotate.")
    st.plotly_chart(fig_mfs(opts[ck], "Membership functions: " + ck), width="stretch")

st.divider()
st.caption("Source: github.com/elsayedelbadawy234/ai312-assignment4-optimization")
