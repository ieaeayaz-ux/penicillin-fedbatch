"""
Step 7: where does the ~10% under-prediction come from?

Uses the fitted parameters from step 6 (no new fitting) on the 30 Raman-control batches.
1. Mean model-minus-data error for P, X, OUR and S in 50-hour windows.
2. The specific production rate the data imply,
       qP_data = (dP/dt + k_h P + D P) / X
   compared with the model's qP, against time and against S.
   If qP_data is higher than the model at low S, the Haldane term is the cause;
   if X is under-predicted, the biomass side is the cause.

Outputs
  results/bias_by_window.csv
  figures/fig6_bias_diagnosis.png
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.config import FIXED
from src.model import Batch, simulate, rates

DATA, RESULTS, FIGS = ROOT / "data", ROOT / "results", ROOT / "figures"
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
DATA_C, MODEL_C = "#1f1f1f", "#00b894"
WINDOWS = [0, 50, 100, 150, 200, 300]


def load_params():
    fp = pd.read_csv(RESULTS / "fitted_parameters.csv")
    val = dict(zip(fp["parameter"], fp["pooled"]))
    p = dict(FIXED)
    for k in ["mu_max", "qP_max", "Y_XS", "Y_XO"]:
        p[k] = float(val[k])
    p["k_h"] = float(val["k_h (from data)"])
    return p


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


if __name__ == "__main__":
    p = load_params()
    print("Parameters used:", {k: round(v, 5) for k, v in p.items()
                               if k in ["mu_max", "qP_max", "Y_XS", "Y_XO", "k_h"]})
    df = pd.read_pickle(DATA / "process_labelled.pkl")
    df = df[df["group"] == "Raman control"]

    err_rows, q_rows = [], []
    for bid, g in df.groupby("batch"):
        b = Batch(g)
        sim = simulate(b, p)
        if sim is None:
            print(f"Batch {bid}: simulation failed")
            continue
        t = b.t
        Xm_at_data = np.interp(b.tX, t, sim["X"])
        for lo, hi in zip(WINDOWS[:-1], WINDOWS[1:]):
            w = (t >= lo) & (t < hi)
            wx = (b.tX >= lo) & (b.tX < hi)
            if w.sum() == 0:
                continue
            err_rows.append({
                "batch": bid, "window": f"{lo}-{hi} h",
                "P_err": np.mean(sim["P"].to_numpy()[w] - b.P[w]),
                "P_data": np.mean(b.P[w]),
                "X_err": np.mean(Xm_at_data[wx] - b.X[wx]) if wx.any() else np.nan,
                "X_data": np.mean(b.X[wx]) if wx.any() else np.nan,
                "OUR_err": np.mean(sim["OUR"].to_numpy()[w] - b.OUR[w]),
                "OUR_data": np.mean(b.OUR[w]),
                "S_model": np.mean(sim["S"].to_numpy()[w]),
                "S_data": np.mean(b.S[w])})

        # data-implied specific production rate, using offline X interpolated in time
        if len(b.tX) >= 3:
            Xd = np.interp(t, b.tX, b.X)
            D = np.array([b.inputs(tt)[2] for tt in t])
            Ps = pd.Series(b.P).rolling(5, center=True, min_periods=1).mean().to_numpy()
            dPdt = np.gradient(Ps, t)
            q_data = (dPdt + p["k_h"] * Ps + D * Ps) / np.maximum(Xd, 1e-3)
            DO = np.array([b.inputs(tt)[3] for tt in t])
            q_model_dataS = np.array([rates(s, d, p)[1] for s, d in zip(b.S, DO)])
            for i in range(len(t)):
                q_rows.append({"batch": bid, "t": t[i], "S_data": b.S[i],
                               "qP_data": q_data[i], "qP_model_at_data_S": q_model_dataS[i]})

    err = pd.DataFrame(err_rows)
    summ = err.groupby("window", sort=False)[["P_err", "P_data", "X_err", "X_data",
                                               "OUR_err", "OUR_data", "S_model", "S_data"]].mean()
    summ.to_csv(RESULTS / "bias_by_window.csv")
    print("\nMean model minus data, Raman-control batches (negative = model too low):")
    print(summ.round(3).to_string())

    q = pd.DataFrame(q_rows)
    q = q[(q["t"] > 30)]
    q["tbin"] = (q["t"] // 25) * 25
    qs = q.groupby("tbin")[["qP_data", "qP_model_at_data_S", "S_data"]].median()
    print("\nSpecific production rate qP (g P per g X per h), medians over batches:")
    print(qs.round(5).to_string())

    edges = [0, 0.005, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 100]
    q["Sbin"] = pd.cut(q["S_data"], edges)
    qsS = q.groupby("Sbin", observed=True).agg(n=("qP_data", "size"), qP_data=("qP_data", "median"),
                                               qP_model=("qP_model_at_data_S", "median"))
    print("\nSame, grouped by measured sugar S (g/L):")
    print(qsS.round(5).to_string())

    # figure: qP over time (data-implied vs model) and biomass error over time
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(qs.index, qs["qP_data"], color=DATA_C, linewidth=2, label="Implied by IndPenSim data")
    ax.plot(qs.index, qs["qP_model_at_data_S"], color=MODEL_C, linewidth=2, linestyle="--",
            label="Model (Haldane at measured S)")
    ax.set_title("Specific production rate qP (g/g·h), median of 30 batches", loc="left", fontsize=10, color=TEXT)
    ax.set_xlabel("Time (h)", color=TEXT2, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    ax = axes[1]
    s2 = summ.reset_index()
    x = np.arange(len(s2))
    ax.bar(x - 0.2, s2["X_err"], width=0.38, color="#6a4ce2", label="Biomass X (g/L)")
    ax.bar(x + 0.2, s2["P_err"], width=0.38, color=MODEL_C, label="Penicillin P (g/L)")
    ax.axhline(0, color=TEXT2, linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(s2["window"], color=TEXT)
    ax.set_title("Mean model minus data by batch phase", loc="left", fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGS / "fig6_bias_diagnosis.png", dpi=200)
    plt.close(fig)
    print("\nSaved results/bias_by_window.csv and figures/fig6_bias_diagnosis.png")
