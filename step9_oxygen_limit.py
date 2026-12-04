"""
Step 9: make dissolved oxygen a model state, so the oxygen limit comes out of the model.

1. kLa from the data, for every hour of each Raman-control batch:
       kLa(t) = OUR(t) / (C* - DO(t))          OUR converted to mg/(L h)
   C* (saturation DO) = highest DO in the first 5 h, before oxygen uptake starts.
   Hours where C* - DO < 0.5 mg/L are filled in (kLa is undefined there), and
   kLa is smoothed over 5 h. kLa keeps the measured profile in every scenario:
   aeration and agitation are run as they were, the viscosity effect of extra
   biomass on kLa is not modelled.
2. DO as a fourth state:
       dDO/dt = kLa (C* - DO) - 1000 * OUR_model - D DO
3. Validation on the measured feed (model DO vs measured DO), then the step 8
   feed scenarios again, now with DO free to fall.
   Flag: model DO below the lowest DO the 30 batches reached on their measured
   feed -> the K_O part of the model is extrapolated there.

Outputs
  results/kla_by_batch.csv
  results/do_validation.csv
  results/feed_experiments_do_state.csv
  figures/fig8_oxygen_limit.png
"""
import sys
import copy
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.model import Batch, rates
from step7_diagnose_bias import load_params
from step8_feed_experiments import scaled, scenarios

DATA, RESULTS, FIGS = ROOT / "data", ROOT / "results", ROOT / "figures"
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C = {"Measured": "#1f1f1f", "Baseline": "#00b894", "Feed +20 %": "#6a4ce2", "Feed +40 %": "#ec4647"}
MIN_GAP = 0.5   # mg/L


def add_kla(b):
    """Attach C* and an hourly kLa profile (1/h) to batch b, from its own data."""
    t, DO = b._t, b._DO
    our_mg = np.interp(t, b.t, b.OUR) * 1000.0           # g/(L h) -> mg/(L h)
    b.cstar = float(np.nanmax(DO[t <= 5.0]))
    gap = b.cstar - DO
    kla = np.where(gap > MIN_GAP, our_mg / np.maximum(gap, MIN_GAP), np.nan)
    kla = pd.Series(kla).ffill().bfill()
    kla = kla.rolling(25, center=True, min_periods=1).mean().to_numpy()
    b._kla = np.clip(kla, 0, np.nanpercentile(kla, 99))
    return b


def rhs_do(tt, y, b, p):
    X, S, P, DO = y
    i = min(np.searchsorted(b._t, tt), len(b._t) - 1)
    Fs, V, D, Foil = b._Fs[i], b._V[i], b._D[i], b._Foil[i]
    DOc = max(DO, 0.0)
    mu, qP = rates(S, DOc, p)
    our = (mu / p["Y_XO"] + qP / p["Y_PO"] + p["m_O"]) * X              # g/(L h)
    dX = mu * X - D * X
    dS = -(mu / p["Y_XS"] + qP / p["Y_PS"] + p["m_S"]) * X \
        + (Fs * p["S_f"] + Foil * p["rho_oil"] * p["oil_eq"]) / V - D * S
    dP = qP * X - p["k_h"] * P - D * P
    dDO = b._kla[i] * (b.cstar - DOc) - 1000.0 * our - D * DOc
    return [dX, dS, dP, dDO]


def simulate_do(b, p):
    y0 = list(b.y0) + [b._DO[0]]
    sol = solve_ivp(rhs_do, (b.t[0], b.t[-1]), y0, t_eval=b.t, args=(b, p),
                    method="LSODA", max_step=0.5, rtol=1e-5, atol=1e-7)
    if not sol.success or sol.y.shape[1] != len(b.t):
        return None
    X, S, P, DO = sol.y
    DO = np.maximum(DO, 0)
    mu, qP = np.vectorize(lambda s, d: rates(s, d, p))(S, DO)
    OUR = (mu / p["Y_XO"] + qP / p["Y_PO"] + p["m_O"]) * X
    return pd.DataFrame({"t": b.t, "X": X, "S": S, "P": P, "DO": DO, "OUR": OUR})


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
    df = pd.read_pickle(DATA / "process_labelled.pkl")
    raman = df[df["group"] == "Raman control"]

    batches = {}
    kla_rows = []
    for bid, g in raman.groupby("batch"):
        b = add_kla(Batch(g))
        batches[bid] = b
        kla_rows.append({"batch": bid, "C_star_mg_L": round(b.cstar, 2),
                         "kLa_median_1_h": round(float(np.median(b._kla)), 1),
                         "kLa_max_1_h": round(float(b._kla.max()), 1),
                         "DO_min_measured": round(float(np.nanmin(b._DO)), 2)})
    kla = pd.DataFrame(kla_rows)
    kla.to_csv(RESULTS / "kla_by_batch.csv", index=False)
    print("kLa and C* from the data (30 Raman-control batches):")
    print(kla.describe().loc[["mean", "min", "max"]].round(2).to_string())
    do_floor = float(kla["DO_min_measured"].min())
    print(f"Lowest DO reached on the measured feed: {do_floor:.2f} mg/L (validated DO range starts here)")

    # validation on the measured feed
    val, traj = [], {}
    for bid, b in batches.items():
        sim = simulate_do(b, p)
        if sim is None:
            print(f"Batch {bid}: simulation failed")
            continue
        DOm = np.interp(b.t, b._t, b._DO)
        traj.setdefault("Measured", []).append(pd.Series(DOm, index=np.round(b.t)))
        traj.setdefault("Baseline", []).append(pd.Series(sim["DO"].to_numpy(), index=np.round(b.t)))
        val.append({"batch": bid,
                    "DO_RMSE_mg_L": float(np.sqrt(np.mean((sim["DO"] - DOm) ** 2))),
                    "DO_bias_mg_L": float(np.mean(sim["DO"] - DOm)),
                    "DO_min_model": float(sim["DO"].min()), "DO_min_measured": float(DOm.min()),
                    "final_kg_model": sim["P"].iloc[-1] * b.V[-1] / 1000,
                    "final_kg_measured": b.P[-1] * b.V[-1] / 1000})
    val = pd.DataFrame(val)
    val["final_error_pct"] = 100 * (val["final_kg_model"] / val["final_kg_measured"] - 1)
    val.to_csv(RESULTS / "do_validation.csv", index=False)
    print("\nValidation on the measured feed, DO as a model state (mean over batches):")
    print(val.drop(columns="batch").mean().round(3).to_string())

    # feed scenarios with DO free
    rows = []
    for bid, b in batches.items():
        for name, f in scenarios(b).items():
            nb, Fs_new = scaled(b, f)
            sim = simulate_do(nb, p)
            if sim is None:
                rows.append({"batch": bid, "scenario": name, "ok": False})
                continue
            if name in ("Feed +20 %", "Feed +40 %"):
                traj.setdefault(name, []).append(pd.Series(sim["DO"].to_numpy(), index=np.round(b.t)))
            rows.append({"batch": bid, "scenario": name, "ok": True,
                         "penicillin_kg": sim["P"].iloc[-1] * nb.V[-1] / 1000,
                         "min_DO": sim["DO"].min(),
                         "hours_DO_below_floor": float((sim["DO"] < do_floor).sum()),
                         "hours_DO_below_1": float((sim["DO"] < 1.0).sum()),
                         "max_V_L": nb._V.max()})
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "feed_experiments_do_state.csv", index=False)
    ok = res[res["ok"]]
    base = ok[ok["scenario"] == "Baseline"].set_index("batch")["penicillin_kg"]
    ok = ok.assign(dP_pct=100 * (ok["penicillin_kg"] / ok["batch"].map(base) - 1))
    order = list(scenarios(next(iter(batches.values()))).keys())
    summ = ok.groupby("scenario").agg(
        change_pct=("dP_pct", "mean"), change_p10=("dP_pct", lambda s: s.quantile(0.1)),
        change_p90=("dP_pct", lambda s: s.quantile(0.9)), min_DO=("min_DO", "min"),
        mean_hours_DO_below_floor=("hours_DO_below_floor", "mean"),
        batches_DO_below_floor=("hours_DO_below_floor", lambda s: int((s > 0).sum())),
        mean_hours_DO_below_1=("hours_DO_below_1", "mean"), max_V_L=("max_V_L", "max")).reindex(order)
    step8 = pd.read_csv(RESULTS / "feed_experiments_summary.csv", index_col=0)
    summ.insert(1, "change_pct_DO_measured_step8", step8["change_pct"].reindex(order))
    print("\nFeed experiments with DO as a model state (30 batches):")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(summ.round(2).to_string())
    if (~res["ok"]).any():
        print(f"\nFailed simulations: {res.loc[~res['ok'], ['batch', 'scenario']].values.tolist()}")

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    for name in ["Measured", "Baseline", "Feed +20 %", "Feed +40 %"]:
        if name not in traj:
            continue
        m = pd.concat(traj[name], axis=1)
        m = m[m.notna().sum(axis=1) >= 0.9 * m.shape[1]].median(axis=1)
        label = {"Measured": "Measured (IndPenSim)", "Baseline": "Model, measured feed"}.get(name, f"Model, {name.lower()}")
        ax.plot(m.index, m.values, color=C[name], linewidth=2,
                linestyle="-" if name == "Measured" else "--", label=label)
    ax.axhline(do_floor, color=TEXT2, linewidth=1, linestyle=":")
    ax.text(5, do_floor + 0.3, "lowest DO on measured feed", color=TEXT2, fontsize=8)
    ax.set_title("Dissolved O₂ (mg/L), median of 30 batches", loc="left", fontsize=10, color=TEXT)
    ax.set_xlabel("Time (h)", color=TEXT2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    style(ax)
    ax = axes[1]
    s2 = summ.drop(index="Baseline")
    x = np.arange(len(s2))
    ax.bar(x - 0.2, s2["change_pct_DO_measured_step8"], width=0.38, color="#b8b8b8", label="DO as measured (step 8)")
    ax.bar(x + 0.2, s2["change_pct"], width=0.38, color=C["Baseline"], label="DO as model state (step 9)")
    ax.axhline(0, color=TEXT2, linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("Feed ", "") for n in s2.index], color=TEXT, fontsize=8)
    ax.set_title("Change in final penicillin vs measured feed (%)", loc="left", fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGS / "fig8_oxygen_limit.png", dpi=200)
    plt.close(fig)
    print("\nSaved results/kla_by_batch.csv, results/do_validation.csv, "
          "results/feed_experiments_do_state.csv, figures/fig8_oxygen_limit.png")
