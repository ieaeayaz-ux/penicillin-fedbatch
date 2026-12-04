"""
Step 6: estimate hydrolysis from the data, calibrate the model on 21 Raman-control
batches, test it on the other 9, and run it on the rest as stress tests.

Uncertainty: the hourly residuals are autocorrelated, so Jacobian-based confidence
intervals are far too narrow. Instead each calibration batch is also fitted on its
own, and the spread of those 21 estimates is reported as batch-to-batch uncertainty.

Outputs
  results/fitted_parameters.csv
  results/per_batch_parameters.csv
  results/model_performance.csv      one row per batch
  figures/fig4_test_batches.png      the 9 test batches, model vs data
  figures/fig5_final_titre.png       predicted vs measured final penicillin, all batches
"""
import sys
from pathlib import Path
import time as clock
import os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.config import FIT, FIXED, CALIB_GROUP, N_CALIB, SEED, SCALE, WEIGHT
from src.model import Batch, simulate

DATA, RESULTS, FIGS = ROOT / "data", ROOT / "results", ROOT / "figures"
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SETS = ["Calibration", "Test", "High recipe/operator", "Low recipe/operator", "Fault"]
COLORS = {"Calibration": "#00b894", "Test": "#00b894", "High recipe/operator": "#6a4ce2",
          "Low recipe/operator": "#ec4647", "Fault": "#f2a600"}


def load_batches():
    df = pd.read_pickle(DATA / "process_labelled.pkl")
    cls = pd.read_csv(RESULTS / "batch_peak_and_loss.csv")[["batch", "class"]]
    df["class"] = df["batch"].map(dict(zip(cls["batch"], cls["class"])))
    return {b: Batch(g) for b, g in df.groupby("batch")}


def estimate_hydrolysis(batches):
    """In the low batches after the peak, S is high so Haldane qP is close to zero:
    dP/dt = -(k_h + D) P  ->  k_h = -dlnP/dt - D."""
    peaks = pd.read_csv(RESULTS / "batch_peak_and_loss.csv").set_index("batch")
    vals = []
    for b in batches.values():
        if b.cls != "Low (<1,500 kg)":
            continue
        after = (b.t > peaks.loc[b.id, "peak_time_h"] + 5) & (b.P > 1) & (b.S > 5)
        if after.sum() < 10:
            continue
        dlnP = np.gradient(np.log(b.P), b.t)
        D = np.array([b.inputs(tt)[2] for tt in b.t])
        vals.extend((-dlnP - D)[after])
    if len(vals) < 20:
        print("Too few post-peak hours with high S to estimate k_h; using 0.002 1/h")
        return 0.002
    k = float(np.median(vals))
    print(f"Hydrolysis k_h from {len(vals)} post-peak hours in low batches: "
          f"median {k:.4f} 1/h (IQR {np.percentile(vals, 25):.4f}-{np.percentile(vals, 75):.4f})")
    return k


def params(theta):
    p = dict(FIXED)
    p.update(dict(zip(FIT, np.exp(theta))))
    return p


def residuals_one(b, p):
    sim = simulate(b, p)
    if sim is None:
        return None
    r = [WEIGHT["P"] * (sim["P"].to_numpy() - b.P) / SCALE["P"],
         WEIGHT["OUR"] * (sim["OUR"].to_numpy() - b.OUR) / SCALE["OUR"],
         WEIGHT["S"] * (sim["S"].to_numpy() - b.S) / SCALE["S"]]
    if len(b.tX):
        r.append(WEIGHT["X"] * (np.interp(b.tX, sim["t"], sim["X"]) - b.X) / SCALE["X"]
                 * np.sqrt(len(b.t) / len(b.tX)))     # offline X is sparse: give it equal weight
    return np.concatenate(r)


def _res_worker(args):
    b, p = args
    r = residuals_one(b, p)
    return r if r is not None else np.full(len(b.t) * 3 + len(b.tX), 50.0)


def _bounds():
    theta0 = np.log([v[0] for v in FIT.values()])
    lo = np.log([v[1] for v in FIT.values()])
    hi = np.log([v[2] for v in FIT.values()])
    return theta0, lo, hi


def fit(calib, pool):
    theta0, lo, hi = _bounds()
    calls = [0]

    def fun(theta):
        calls[0] += 1
        p = params(theta)
        res = np.concatenate(list(pool.map(_res_worker, [(b, p) for b in calib])))
        if calls[0] % 10 == 0:
            print(f"  {calls[0]} model runs, cost {0.5 * np.sum(res ** 2):,.0f}")
        return res

    t0 = clock.time()
    sol = least_squares(fun, theta0, bounds=(lo, hi), x_scale=1.0, diff_step=1e-3, max_nfev=200)
    print(f"Pooled fit finished in {clock.time() - t0:.0f} s, {sol.nfev} evaluations, status: {sol.message}")
    J = sol.jac
    try:
        cov = np.linalg.inv(J.T @ J)
        se = np.sqrt(np.diag(cov))
        print("\nParameter correlation (|r| above 0.9 means the two are hard to tell apart):")
        print(pd.DataFrame(cov / np.outer(se, se), index=list(FIT), columns=list(FIT)).round(2).to_string())
    except np.linalg.LinAlgError:
        print("Correlation matrix could not be computed (singular Jacobian)")
    return sol.x


def _fit_one_batch(args):
    b, theta_start, k_h = args
    FIXED["k_h"] = k_h              # worker processes start fresh, so pass k_h in
    _, lo, hi = _bounds()

    def fun(theta):
        r = residuals_one(b, params(theta))
        return r if r is not None else np.full(len(b.t) * 3 + len(b.tX), 50.0)
    sol = least_squares(fun, theta_start, bounds=(lo, hi), diff_step=1e-3, max_nfev=60)
    return b.id, np.exp(sol.x)


def batch_spread(calib, theta_pooled, pool):
    t0 = clock.time()
    out = list(pool.map(_fit_one_batch, [(b, theta_pooled, FIXED["k_h"]) for b in calib]))
    per = pd.DataFrame([dict(batch=i, **dict(zip(FIT, v))) for i, v in out])
    per.to_csv(RESULTS / "per_batch_parameters.csv", index=False)
    print(f"Per-batch fits finished in {clock.time() - t0:.0f} s")
    rows = []
    for i, name in enumerate(FIT):
        v = per[name]
        lo_b, hi_b = FIT[name][1], FIT[name][2]
        rows.append({"parameter": name, "pooled": float(np.exp(theta_pooled[i])),
                     "batch_median": v.median(), "batch_p2.5": v.quantile(0.025),
                     "batch_p97.5": v.quantile(0.975), "batch_cv_pct": 100 * v.std() / v.mean(),
                     "n_batches_at_bound": int(((v <= lo_b * 1.01) | (v >= hi_b * 0.99)).sum())})
    return pd.DataFrame(rows)


def score(b, p, set_name):
    sim = simulate(b, p)
    if sim is None:
        return {"batch": b.id, "set": set_name, "ok": False}
    P, Pm = sim["P"].to_numpy(), b.P
    ss = np.sum((Pm - Pm.mean()) ** 2)
    kg_m = b.P[-1] * b.V[-1] / 1000
    kg_p = P[-1] * b.V[-1] / 1000
    xr = np.sqrt(np.mean((np.interp(b.tX, sim["t"], sim["X"]) - b.X) ** 2)) if len(b.tX) else np.nan
    return {"batch": b.id, "group": b.group, "set": set_name, "ok": True,
            "final_kg_measured": round(kg_m, 0), "final_kg_model": round(kg_p, 0),
            "final_error_pct": round(100 * (kg_p - kg_m) / kg_m, 1),
            "R2_P": round(1 - np.sum((P - Pm) ** 2) / ss, 3) if ss > 0 else np.nan,
            "RMSE_P_g_L": round(float(np.sqrt(np.mean((P - Pm) ** 2))), 2),
            "RMSE_X_g_L": round(float(xr), 2),
            "RMSE_OUR": round(float(np.sqrt(np.mean((sim["OUR"].to_numpy() - b.OUR) ** 2))), 3)}


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig4(test, p, perf):
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharex=True, sharey=True)
    for ax, b in zip(axes.flat, test):
        sim = simulate(b, p)
        ax.plot(b.t, b.P, color=TEXT, linewidth=2, label="IndPenSim")
        ax.plot(sim["t"], sim["P"], color="#00b894", linewidth=2, linestyle="--", label="Model")
        r = perf.set_index("batch").loc[b.id]
        ax.set_title(f"Batch {b.id}   R² {r['R2_P']:.2f}   final {r['final_error_pct']:+.0f}%",
                     loc="left", fontsize=9, color=TEXT)
        style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Time (h)", color=TEXT2, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("Penicillin (g/L)", color=TEXT2, fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Model vs data on the 9 Raman-control test batches (not used in calibration)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGS / "fig4_test_batches.png", dpi=200)
    plt.close(fig)


def fig5(perf):
    fig, ax = plt.subplots(figsize=(6.8, 6))
    d = perf[perf["ok"]]
    lim = (0, max(d["final_kg_measured"].max(), d["final_kg_model"].max()) * 1.05)
    ax.plot(lim, lim, color=TEXT2, linewidth=1, zorder=1)
    for s in SETS:
        g = d[d["set"] == s]
        hollow = s == "Calibration"
        ax.scatter(g["final_kg_measured"], g["final_kg_model"], s=40,
                   facecolor="white" if hollow else COLORS[s],
                   edgecolor=COLORS[s] if hollow else "white", linewidth=1.5 if hollow else 1.2,
                   zorder=3, label=f"{s} (n={len(g)})")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel("Measured final penicillin (kg)", color=TEXT2, fontsize=10)
    ax.set_ylabel("Model final penicillin (kg)", color=TEXT2, fontsize=10)
    ax.set_title("Final penicillin per batch, model vs IndPenSim\nline = perfect prediction",
                 loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "fig5_final_titre.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    batches = load_batches()
    FIXED["k_h"] = estimate_hydrolysis(batches)

    raman = sorted(b for b, x in batches.items() if x.group == CALIB_GROUP)
    rng = np.random.default_rng(SEED)
    calib_ids = sorted(rng.choice(raman, N_CALIB, replace=False).tolist())
    test_ids = [b for b in raman if b not in calib_ids]
    print(f"Calibration batches: {calib_ids}\nTest batches: {test_ids}\n")

    calib = [batches[b] for b in calib_ids]
    n_workers = max(1, (os.cpu_count() or 2) - 1)
    print(f"Running on {n_workers} CPU cores")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as pool:
        theta = fit(calib, pool)
        pt = batch_spread(calib, theta, pool)
    p = params(theta)
    print("\nFitted parameters: pooled fit, and spread when each calibration batch is fitted alone:")
    print(pt.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    pd.concat([pt, pd.DataFrame([{"parameter": "k_h (from data)", "pooled": FIXED["k_h"]}])]) \
        .to_csv(RESULTS / "fitted_parameters.csv", index=False)

    def set_of(b):
        x = batches[b]
        if b in calib_ids:
            return "Calibration"
        if b in test_ids:
            return "Test"
        if x.group == "Fault":
            return "Fault"
        return {"High (>2,000 kg)": "High recipe/operator",
                "Low (<1,500 kg)": "Low recipe/operator"}.get(x.cls, "Other recipe/operator")

    perf = pd.DataFrame([score(batches[b], p, set_of(b)) for b in sorted(batches)])
    perf.to_csv(RESULTS / "model_performance.csv", index=False)
    order = SETS + ["Other recipe/operator"]
    summ = perf[perf["ok"]].groupby("set").agg(
        n=("batch", "size"), R2_P_median=("R2_P", "median"), RMSE_P=("RMSE_P_g_L", "mean"),
        RMSE_X=("RMSE_X_g_L", "mean"), RMSE_OUR=("RMSE_OUR", "mean"),
        final_error_pct_mean=("final_error_pct", "mean"),
        final_abs_error_pct=("final_error_pct", lambda s: s.abs().mean())).reindex(order).dropna(how="all")
    print("\nModel performance by set:")
    print(summ.round(2).to_string())
    if (~perf["ok"]).any():
        print(f"Simulation failed for batches: {perf.loc[~perf['ok'], 'batch'].tolist()}")

    fig4([batches[b] for b in test_ids], p, perf)
    fig5(perf)
    print("\nSaved results/fitted_parameters.csv, results/model_performance.csv, "
          "figures/fig4_test_batches.png, figures/fig5_final_titre.png")
