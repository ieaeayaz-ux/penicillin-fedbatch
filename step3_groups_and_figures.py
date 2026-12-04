"""
Step 3: fix the shifted label columns, find fault onsets, and make the
first two figures.

The CSV header "0 - No Raman spec, 1-Raman spec recorded, 2-PAT control" was
split at its commas, so from column 33 on each name sits two columns to the
right of its data. Correct mapping (checked in step 2):
    c32  control_ref  1 = operator controlled (batches 31-60)
    c33  pat_ref      2 = Raman (PAT) control  (batches 61-90)
    c34  batch_no     1-100
    c36  fault_flag   1 = fault batch          (batches 91-100)

Outputs
  data/process_labelled.pkl
  results/batch_metrics_labelled.csv
  results/fault_onsets.csv
  figures/fig1_penicillin_by_group.png
  figures/fig2_penicillin_mass_per_batch.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA, RESULTS, FIGS = ROOT / "data", ROOT / "results", ROOT / "figures"
FIGS.mkdir(exist_ok=True)

GROUPS = ["Recipe", "Operator", "Raman control", "Fault"]
COLORS = {"Recipe": "#257de0", "Operator": "#f47230",
          "Raman control": "#00b894", "Fault": "#f2a600"}
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def label(df):
    c = df.columns
    df = df.rename(columns={c[32]: "control_ref", c[33]: "pat_ref",
                            c[34]: "batch_no", c[36]: "fault_flag",
                            c[31]: "fault_ref"})
    df = df.drop(columns=[c[35], c[37], c[38]])
    # check: the batch number in the file must equal our time-reset split
    mismatch = (df.groupby("batch")["batch_no"].first() != df["batch"].unique()).sum()
    print(f"Batch number in file vs time-reset split: {mismatch} mismatches")

    first = df.groupby("batch")[["control_ref", "pat_ref", "fault_flag"]].first()
    grp = np.where(first["fault_flag"] == 1, "Fault",
          np.where(first["pat_ref"] == 2, "Raman control",
          np.where(first["control_ref"] == 1, "Operator", "Recipe")))
    gmap = dict(zip(first.index, grp))
    df["group"] = df["batch"].map(gmap)
    print(pd.Series(grp).value_counts().reindex(GROUPS).to_string())
    return df, gmap


def fault_onsets(df):
    t = df.columns[0]
    rows = []
    for b, g in df[df["group"] == "Fault"].groupby("batch"):
        f = pd.to_numeric(g["fault_ref"], errors="coerce").fillna(0)
        on = g.loc[f != 0, t]
        rows.append({"batch": b,
                     "fault_codes": ",".join(str(int(v)) for v in sorted(f[f != 0].unique())),
                     "onset_h": round(on.min(), 1) if len(on) else np.nan,
                     "end_h": round(on.max(), 1) if len(on) else np.nan,
                     "hours_in_fault": round(len(on) * 0.2, 1)})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "fault_onsets.csv", index=False)
    print("\nFault batches:")
    print(out.to_string(index=False))
    return out


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig1(df):
    """Median penicillin concentration over time per group, with interquartile band."""
    t = df.columns[0]
    P = [c for c in df.columns if "Penicillin concentration(P:" in c][0]
    df = df.assign(t_grid=(df[t] / 2).round() * 2)        # 2-hour bins
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ends = []
    for gname in GROUPS:
        sub = df[df["group"] == gname]
        per = sub.groupby(["t_grid", "batch"])[P].mean().unstack()
        per = per[per.notna().sum(axis=1) >= 0.9 * per.shape[1]]   # only times at least 90% of batches reach
        med, q1, q3 = per.median(axis=1), per.quantile(0.25, axis=1), per.quantile(0.75, axis=1)
        ax.fill_between(med.index, q1, q3, color=COLORS[gname], alpha=0.15, linewidth=0)
        ax.plot(med.index, med, color=COLORS[gname], linewidth=2, label=f"{gname} (n={per.shape[1]})")
        ends.append((med.index[-1], med.iloc[-1], gname))
    # direct labels at line ends, nudged apart
    ends.sort(key=lambda e: e[1])
    last_y = -1e9
    for x, y, gname in ends:
        y = max(y, last_y + 1.4)
        ax.text(x + 3, y, gname, color=TEXT, fontsize=9, va="center")
        last_y = y
    style(ax)
    ax.set_xlim(0, 265)
    ax.set_xlabel("Time (h)", color=TEXT2, fontsize=10)
    ax.set_ylabel("Penicillin (g/L)", color=TEXT2, fontsize=10)
    ax.set_title("Penicillin concentration by control strategy\nmedian and interquartile range, IndPenSim (simulated 100 m³ fed-batch)",
                 loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(FIGS / "fig1_penicillin_by_group.png", dpi=200)
    plt.close(fig)


def fig2(m):
    """Penicillin mass harvested per batch, one dot per batch, grouped."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    rng = np.random.default_rng(0)
    for i, gname in enumerate(GROUPS):
        v = m.loc[m["group"] == gname, "penicillin_kg"].to_numpy()
        x = i + rng.uniform(-0.18, 0.18, len(v))
        ax.scatter(x, v, s=36, color=COLORS[gname], edgecolor="white", linewidth=1.2, zorder=3)
        med = np.median(v)
        ax.hlines(med, i - 0.3, i + 0.3, color=TEXT, linewidth=2, zorder=4)
        ax.text(i + 0.33, med, f"{med:,.0f} kg", color=TEXT, fontsize=9, va="center")
    style(ax)
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels([f"{g}\n(n={(m['group'] == g).sum()})" for g in GROUPS], color=TEXT)
    ax.set_xlim(-0.5, len(GROUPS) - 0.3)
    ax.set_ylabel("Penicillin harvested per batch (kg)", color=TEXT2, fontsize=10)
    ax.set_title("Penicillin per batch, black line = median\nIndPenSim (simulated 100 m³ fed-batch)",
                 loc="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGS / "fig2_penicillin_mass_per_batch.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_pickle(DATA / "process.pkl")
    df, gmap = label(df)
    df.to_pickle(DATA / "process_labelled.pkl")

    m = pd.read_csv(RESULTS / "batch_metrics.csv")
    m["group"] = m["batch"].map(gmap)
    m.to_csv(RESULTS / "batch_metrics_labelled.csv", index=False)

    fault_onsets(df)

    cols = ["penicillin_kg", "productivity_kg_h", "final_P_g_L", "sugar_feed_L", "min_DO_mg_L"]
    summary = m.groupby("group")[cols].agg(["mean", "std"]).reindex(GROUPS).round(2)
    print("\nBy group (mean, std):")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(summary.to_string())

    # penicillin per litre of sugar feed: is Raman control more efficient, or just feeding more?
    m["kg_per_m3_feed"] = m["penicillin_kg"] / (m["sugar_feed_L"] / 1000)
    print("\nPenicillin per m³ sugar feed (kg/m³):")
    print(m.groupby("group")["kg_per_m3_feed"].mean().reindex(GROUPS).round(1).to_string())

    fig1(df)
    fig2(m)
    print("\nSaved figures/fig1_penicillin_by_group.png and figures/fig2_penicillin_mass_per_batch.png")
