"""
Step 8: feed experiments with the calibrated model.

Each scenario changes the sugar feed of all 30 Raman-control batches and re-runs the
model. Volume and dilution are recalculated for the changed feed; oil, DO and all
other inputs stay as measured.

Scenarios
  Feed -20 % ... +40 %   the whole sugar feed scaled
  Front-loaded          +20 % before 120 h, less after, same total sugar
  Back-loaded           -20 % before 120 h, more after, same total sugar

Every result is checked against what the model was validated on:
  S range      mean sugar after 50 h above 0.2 g/L -> Haldane shape not tested there
  O2 transfer  model OUR above the highest 5-hour average OUR sustained in any
               non-fault batch -> the real fermenter has not shown it can supply
               that oxygen (DO is taken as measured)
  Volume       broth volume above 100 m3 -> exceeds the vessel

Outputs
  results/feed_experiments.csv          per batch and scenario
  results/feed_experiments_summary.csv
  figures/fig7_feed_experiments.png
"""
import sys
import copy
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.model import Batch, simulate
from step7_diagnose_bias import load_params

DATA, RESULTS, FIGS = ROOT / "data", ROOT / "results", ROOT / "figures"
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
OK_C, FLAG_C = "#00b894", "#ec4647"
S_TESTED = 0.2          # g/L, highest sugar level the model was checked against (high recipe batches)
V_MAX = 100_000.0       # L, IndPenSim vessel
T_SPLIT = 120.0         # h, split point for front/back-loaded feeds


def scaled(b, f_of_t):
    """Copy of batch b with sugar feed multiplied by f_of_t(time)."""
    nb = copy.copy(b)
    t = b._t
    Fs_new = b._Fs * f_of_t(t)
    dF = Fs_new - b._Fs
    dV = np.concatenate([[0.0], np.cumsum(0.5 * (dF[1:] + dF[:-1]) * np.diff(t))])
    V_new = b._V + dV
    nb._Fs, nb._V = Fs_new, V_new
    nb._D = np.clip((b._D * b._V + dF) / V_new, 0, None)
    nb.V = np.interp(b.t, t, V_new)
    return nb, Fs_new


def same_total(b, early):
    """Factor for after T_SPLIT so that total sugar stays the same."""
    t, Fs = b._t, b._Fs
    dt = np.diff(t, prepend=t[0])
    e = np.sum(Fs[t < T_SPLIT] * dt[t < T_SPLIT])
    l = np.sum(Fs[t >= T_SPLIT] * dt[t >= T_SPLIT])
    return (e + l - early * e) / l if l > 0 else 1.0


def scenarios(b):
    out = {"Baseline": lambda t: np.ones_like(t)}
    for pct in [-20, -10, 10, 20, 40]:
        out[f"Feed {pct:+d} %"] = (lambda k: (lambda t: np.full_like(t, k)))(1 + pct / 100)
    for name, early in [("Front-loaded", 1.2), ("Back-loaded", 0.8)]:
        late = same_total(b, early)
        out[name] = (lambda e, l: (lambda t: np.where(t < T_SPLIT, e, l)))(early, late)
    return out


if __name__ == "__main__":
    p = load_params()
    df = pd.read_pickle(DATA / "process_labelled.pkl")
    our_col = [c for c in df.columns if "Oxygen Uptake Rate" in c][0]
    our = pd.to_numeric(df[our_col], errors="coerce")
    top = df.iloc[int(np.nanargmax(our.to_numpy()))]
    print(f"Single highest OUR value: {our.max():.2f} (batch {top['batch']}, {top['group']}, "
          f"t = {top[df.columns[0]]:.1f} h); not used as the limit")
    sustained = (df.assign(our=our.to_numpy())[df["group"] != "Fault"]
                 .groupby("batch")["our"].apply(lambda s: s.rolling(25, min_periods=25).mean().max()))
    our_cap = float(sustained.max())
    print(f"Oxygen transfer limit used: highest 5-h average OUR in any non-fault batch = {our_cap:.2f} "
          f"(batch {sustained.idxmax()}); median batch maximum {sustained.median():.2f}")

    rows = []
    raman = df[df["group"] == "Raman control"]
    for bid, g in raman.groupby("batch"):
        b = Batch(g)
        for name, f in scenarios(b).items():
            nb, Fs_new = scaled(b, f)
            sim = simulate(nb, p)
            if sim is None:
                rows.append({"batch": bid, "scenario": name, "ok": False})
                continue
            dt = np.diff(b._t, prepend=b._t[0])
            late = sim["t"] > 50
            rows.append({
                "batch": bid, "scenario": name, "ok": True,
                "late_factor": float(f(np.array([T_SPLIT + 1.0]))[0]),
                "penicillin_kg": sim["P"].iloc[-1] * nb.V[-1] / 1000,
                "sugar_kg": float(np.sum(Fs_new * dt)) * p["S_f"] / 1000,
                "mean_S_after_50h": sim["S"][late].mean(),
                "max_OUR": sim["OUR"].max(),
                "max_V_L": nb._V.max()})
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "feed_experiments.csv", index=False)

    ok = res[res["ok"]]
    base = ok[ok["scenario"] == "Baseline"].set_index("batch")
    ok = ok.join(base[["penicillin_kg", "sugar_kg"]], on="batch", rsuffix="_base")
    ok["dP_pct"] = 100 * (ok["penicillin_kg"] / ok["penicillin_kg_base"] - 1)
    ok["dS_pct"] = 100 * (ok["sugar_kg"] / ok["sugar_kg_base"] - 1)
    ok["yield"] = ok["penicillin_kg"] / ok["sugar_kg"]
    ok["flag_S"] = ok["mean_S_after_50h"] > S_TESTED
    ok["flag_O2"] = ok["max_OUR"] > our_cap
    ok["flag_V"] = ok["max_V_L"] > V_MAX

    order = list(scenarios(Batch(raman[raman["batch"] == raman["batch"].min()])).keys())
    summ = ok.groupby("scenario").agg(
        penicillin_kg=("penicillin_kg", "mean"), change_pct=("dP_pct", "mean"),
        change_p10=("dP_pct", lambda s: s.quantile(0.1)), change_p90=("dP_pct", lambda s: s.quantile(0.9)),
        sugar_change_pct=("dS_pct", "mean"), late_feed_factor=("late_factor", "mean"),
        kg_P_per_kg_sugar=("yield", "mean"),
        mean_S=("mean_S_after_50h", "mean"), max_OUR=("max_OUR", "max"), max_V_L=("max_V_L", "max"),
        batches_S_untested=("flag_S", "sum"), batches_O2_over=("flag_O2", "sum"),
        batches_V_over=("flag_V", "sum")).reindex(order)
    summ.to_csv(RESULTS / "feed_experiments_summary.csv")
    print(f"\nFeed experiments on {base.shape[0]} Raman-control batches (mean over batches):")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(summ.round(3).to_string())
    if (~res["ok"]).any():
        print(f"\nFailed simulations: {res.loc[~res['ok'], ['batch', 'scenario']].values.tolist()}")

    # figure: penicillin change vs sugar change, one point per scenario
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.axhline(0, color=GRID, linewidth=1)
    ax.axvline(0, color=GRID, linewidth=1)
    for name, r in summ.iterrows():
        if name == "Baseline":
            continue
        flagged = (r["batches_S_untested"] + r["batches_O2_over"] + r["batches_V_over"]) > 0
        c = FLAG_C if flagged else OK_C
        ax.errorbar(r["sugar_change_pct"], r["change_pct"],
                    yerr=[[r["change_pct"] - r["change_p10"]], [r["change_p90"] - r["change_pct"]]],
                    fmt="o", color=c, markersize=8, markeredgecolor="white", capsize=3, linewidth=1.2)
        ax.annotate(name, (r["sugar_change_pct"], r["change_pct"]), xytext=(8, 4),
                    textcoords="offset points", fontsize=9, color=TEXT)
    xs = summ["sugar_change_pct"]
    ax.set_xlim(xs.min() - 5, xs.max() + 14)
    ax.plot([], [], "o", color=OK_C, label="Within validated range")
    ax.plot([], [], "o", color=FLAG_C, label="Outside validated range in ≥1 batch")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.set_xlabel("Change in sugar fed (%)", color=TEXT2, fontsize=10)
    ax.set_ylabel("Change in final penicillin (%)", color=TEXT2, fontsize=10)
    ax.set_title("Feed strategies vs measured Raman-control feed, 30 batches\n"
                 "points = mean, bars = 10th to 90th percentile across batches",
                 loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS / "fig7_feed_experiments.png", dpi=200)
    plt.close(fig)
    print("\nSaved results/feed_experiments.csv, results/feed_experiments_summary.csv, "
          "figures/fig7_feed_experiments.png")
