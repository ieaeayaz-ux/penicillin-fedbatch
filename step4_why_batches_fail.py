"""
Step 4: why do some recipe and operator batches end with far less penicillin?

Recipe and operator batches are split into
    high  : more than 2,000 kg penicillin harvested
    low   : less than 1,500 kg
and compared with the Raman-control batches, variable by variable.

Outputs
  results/high_vs_low.csv            per-group means of each variable
  results/batch_peak_and_loss.csv    when P peaks in each batch, and how much is lost after
  figures/fig3_high_vs_low_batches.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA, RESULTS, FIGS = ROOT / "data", ROOT / "results", ROOT / "figures"

CLASSES = ["High (>2,000 kg)", "Low (<1,500 kg)", "Raman control"]
COLORS = {"High (>2,000 kg)": "#6a4ce2", "Low (<1,500 kg)": "#ec4647",
          "Raman control": "#00b894"}
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def col(df, key):
    hits = [c for c in df.columns if key.lower() in c.lower()]
    if not hits:
        raise KeyError(key)
    return hits[0]


def classify(df, m):
    m = m.copy()
    m["class"] = None
    ro = m["group"].isin(["Recipe", "Operator"])
    m.loc[ro & (m["penicillin_kg"] > 2000), "class"] = CLASSES[0]
    m.loc[ro & (m["penicillin_kg"] < 1500), "class"] = CLASSES[1]
    m.loc[m["group"] == "Raman control", "class"] = CLASSES[2]
    print("Batches per class (recipe/operator between 1,500 and 2,000 kg are left out):")
    print(pd.crosstab(m["class"].fillna("left out"), m["group"]).to_string())
    df["class"] = df["batch"].map(dict(zip(m["batch"], m["class"])))
    return df, m


def peak_and_loss(df, m):
    t = df.columns[0]
    P, V = col(df, "Penicillin concentration(P:"), col(df, "Vessel Volume")
    rows = []
    for b, g in df.groupby("batch"):
        mass = g[P].to_numpy(float) * g[V].to_numpy(float) / 1000
        i = int(np.argmax(mass))
        rows.append({"batch": b, "peak_time_h": round(g[t].iloc[i], 1),
                     "peak_kg": round(mass[i], 0), "final_kg": round(mass[-1], 0),
                     "lost_after_peak_kg": round(mass[i] - mass[-1], 0)})
    out = pd.DataFrame(rows).merge(m[["batch", "group", "class"]], on="batch")
    out.to_csv(RESULTS / "batch_peak_and_loss.csv", index=False)
    print("\nPenicillin mass peak and loss after the peak (mean per class):")
    print(out.groupby("class")[["peak_time_h", "peak_kg", "final_kg", "lost_after_peak_kg"]]
          .mean().reindex(CLASSES).round(0).to_string())
    return out


def compare(df):
    keys = {"S (g/L)": "Substrate concentration", "Sugar feed (L/h)": "Sugar feed rate",
            "DO (mg/L)": "Dissolved oxygen", "OUR": "Oxygen Uptake Rate",
            "pH": "pH(pH", "T (K)": "Temperature(T", "Aeration (L/h)": "Aeration rate",
            "RPM": "Agitator RPM", "Viscosity (cP)": "Viscosity",
            "X offline (g/L)": "X_offline", "PAA offline (g/L)": "PAA_offline",
            "NH3 offline (g/L)": "NH3_offline"}
    t = df.columns[0]
    sub = df[df["class"].notna()]
    rows = {}
    for name, key in keys.items():
        c = col(df, key)
        v = pd.to_numeric(sub[c], errors="coerce")
        early = v[sub[t] < 100].groupby(sub["class"]).mean()
        late = v[sub[t] >= 100].groupby(sub["class"]).mean()
        rows[name + "  t<100 h"] = early
        rows[name + "  t>=100 h"] = late
    tab = pd.DataFrame(rows).T[CLASSES]
    tab.to_csv(RESULTS / "high_vs_low.csv")
    print("\nMean of each variable before and after 100 h:")
    with pd.option_context("display.width", 200):
        print(tab.round(3).to_string())
    return keys


def fig3(df):
    t = df.columns[0]
    panels = [("Penicillin (g/L)", "Penicillin concentration(P:", 2),
              ("Substrate S (g/L)", "Substrate concentration", 2),
              ("Sugar feed (L/h)", "Sugar feed rate", 2),
              ("Dissolved O₂ (mg/L)", "Dissolved oxygen", 2),
              ("Biomass X, offline (g/L)", "X_offline", 12),
              ("Viscosity, offline (cP)", "Viscosity", 12)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    sub = df[df["class"].notna()]
    for ax, (title, key, binw) in zip(axes.flat, panels):
        c = col(df, key)
        d = sub[[t, "batch", "class", c]].copy()
        d[c] = pd.to_numeric(d[c], errors="coerce")
        d = d.dropna(subset=[c])
        d["tb"] = (d[t] / binw).round() * binw
        for cl in CLASSES:
            g = d[d["class"] == cl]
            n = g["batch"].nunique()
            per = g.groupby(["tb", "batch"])[c].mean().unstack()
            per = per[per.notna().sum(axis=1) >= 0.5 * n] if binw > 2 else \
                  per[per.notna().sum(axis=1) >= 0.9 * n]
            med = per.median(axis=1)
            ax.plot(med.index, med, color=COLORS[cl], linewidth=2,
                    marker="o" if binw > 2 else None, markersize=4,
                    label=f"{cl}, n={n}")
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        for s in ["left", "bottom"]:
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=8)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_xlabel("Time (h)", color=TEXT2, fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.005, 0.965), ncol=3, frameon=False, fontsize=9, labelcolor=TEXT)
    fig.suptitle("Recipe and operator batches split by harvest, compared with Raman control (medians)",
                 x=0.01, ha="left", fontsize=11, color=TEXT, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(FIGS / "fig3_high_vs_low_batches.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_pickle(DATA / "process_labelled.pkl")
    m = pd.read_csv(RESULTS / "batch_metrics_labelled.csv")
    df, m = classify(df, m)
    peak_and_loss(df, m)
    compare(df)
    fig3(df)
    print("\nSaved figures/fig3_high_vs_low_batches.png")
