"""
Step 2: extract the process variables once, check the label columns,
and compute per-batch metrics.

Outputs
  data/process.pkl           process columns only, with a 'batch' column
  results/label_check.csv    values of columns 31-38 at the start of each batch
  results/batch_metrics.csv  key numbers per batch
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
N_PROCESS = 39


def find_csv():
    csvs = sorted(DATA.glob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
    if not csvs:
        raise SystemExit("No CSV file in data/.")
    return csvs[0]


def load_process(csv_path):
    pkl = DATA / "process.pkl"
    if pkl.exists():
        print(f"Loading cached {pkl.name}")
        return pd.read_pickle(pkl)
    print(f"Reading process columns from {csv_path.name} (takes a few minutes) ...")
    df = pd.read_csv(csv_path, usecols=range(N_PROCESS), low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    t = df.columns[0]
    df["batch"] = (df[t].diff() < 0).cumsum() + 1
    df.to_pickle(pkl)
    print(f"Saved {pkl.relative_to(ROOT)}  ({pkl.stat().st_size / 1e6:.0f} MB)")
    return df


def col(df, key):
    hits = [c for c in df.columns if key.lower() in c.lower()]
    if not hits:
        raise KeyError(key)
    return hits[0]


def label_check(df):
    """First value of columns 31-38 in each batch, plus how many NaNs each column has."""
    label_cols = list(df.columns[31:N_PROCESS])
    first = df.groupby("batch")[label_cols].first()
    # fault columns: did the batch have any nonzero value at any time?
    for c in label_cols:
        if "fault" in c.lower():
            first[c + " [any nonzero]"] = df.groupby("batch")[c].apply(
                lambda s: bool((pd.to_numeric(s, errors="coerce").fillna(0) != 0).any()))
    first.to_csv(RESULTS / "label_check.csv")

    print("\nNaN count per label column (113,935 rows in total):")
    for c in label_cols:
        print(f"  {df[c].isna().sum():>7}  {c}")

    print("\nDistinct first-row values per batch, by column:")
    for c in label_cols:
        vals = first[c].astype(str).value_counts().sort_index()
        summary = ", ".join(f"{v} x{n}" for v, n in vals.items())
        if len(summary) > 110:
            summary = summary[:110] + " ..."
        print(f"  {c}\n      {summary}")

    show = [1, 30, 31, 60, 61, 90, 91, 100]
    print("\nLabel columns for batches 1, 30, 31, 60, 61, 90, 91, 100:")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        short = first.loc[[b for b in show if b in first.index], label_cols]
        short.columns = [f"c{31 + i}" for i in range(len(label_cols))]
        print(short.to_string())
    return first


def batch_metrics(df):
    t = df.columns[0]
    P = col(df, "Penicillin concentration(P:")
    V = col(df, "Vessel Volume")
    Fs = col(df, "Sugar feed rate")
    DO = col(df, "Dissolved oxygen")
    OUR = col(df, "Oxygen Uptake Rate")
    X = col(df, "X_offline")
    S = col(df, "Substrate concentration")

    rows = []
    for b, g in df.groupby("batch"):
        g = g.sort_values(t)
        time = g[t].to_numpy(dtype=float)
        dt = np.diff(time, prepend=time[0])
        p = g[P].to_numpy(dtype=float)
        v = g[V].to_numpy(dtype=float)
        duration = time[-1] - time[0]
        mass_kg = p[-1] * v[-1] / 1000.0
        xoff = pd.to_numeric(g[X], errors="coerce").dropna()
        rows.append({
            "batch": b,
            "duration_h": round(duration, 1),
            "final_P_g_L": round(p[-1], 2),
            "final_V_L": round(v[-1], 0),
            "penicillin_kg": round(mass_kg, 1),
            "productivity_kg_h": round(mass_kg / duration, 3) if duration > 0 else np.nan,
            "sugar_feed_L": round(float(np.sum(g[Fs].to_numpy(dtype=float) * dt)), 0),
            "max_X_offline_g_L": round(xoff.max(), 1) if len(xoff) else np.nan,
            "n_X_samples": len(xoff),
            "min_DO_mg_L": round(g[DO].min(), 2),
            "mean_DO_mg_L": round(g[DO].mean(), 2),
            "mean_OUR": round(g[OUR].mean(), 3),
            "max_OUR": round(g[OUR].max(), 3),
            "mean_S_g_L": round(g[S].mean(), 3),
        })
    m = pd.DataFrame(rows)
    m.to_csv(RESULTS / "batch_metrics.csv", index=False)

    print("\nPer-batch metrics, mean by block of batch numbers:")
    m["block"] = pd.cut(m["batch"], [0, 30, 60, 90, 100],
                        labels=["1-30", "31-60", "61-90", "91-100"])
    cols = ["duration_h", "final_P_g_L", "penicillin_kg", "productivity_kg_h",
            "sugar_feed_L", "max_X_offline_g_L", "min_DO_mg_L", "mean_OUR"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(m.groupby("block", observed=True)[cols].mean().round(2).to_string())
    print(f"\nX_offline samples per batch: min {m['n_X_samples'].min()}, "
          f"max {m['n_X_samples'].max()}")
    return m


if __name__ == "__main__":
    df = load_process(find_csv())
    print(f"{len(df):,} rows, {df['batch'].nunique()} batches")
    label_check(df)
    batch_metrics(df)
    print("\nSaved results/label_check.csv and results/batch_metrics.csv")
