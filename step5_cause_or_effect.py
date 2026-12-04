"""
Step 5: in the low batches, what goes wrong first?

For every recipe/operator batch it finds
  - when substrate S first rises above 1 g/L
  - when offline PAA first rises above 2,000 (the high batches stay around 1,100-1,600)
  - when the penicillin mass peaks
and the total PAA, sugar and oil fed. If PAA rises before S accumulates and the
low batches were fed more PAA, PAA overdosing is the likely cause; if S rises
first, the cells stop taking up sugar for another reason.

Output: results/failure_timing.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
S_LIMIT, PAA_LIMIT = 1.0, 2000.0
T_START = 50.0   # ignore the initial batch sugar: look for S build-up only after 50 h


def col(df, key):
    return [c for c in df.columns if key.lower() in c.lower()][0]


def first_time(time, values, limit, after=0.0):
    hit = np.where((values > limit) & (time > after))[0]
    return round(float(time[hit[0]]), 1) if len(hit) else np.nan


if __name__ == "__main__":
    df = pd.read_pickle(DATA / "process_labelled.pkl")
    peaks = pd.read_csv(RESULTS / "batch_peak_and_loss.csv")
    t = df.columns[0]
    S, PAA, Fpaa = col(df, "Substrate concentration"), col(df, "PAA_offline"), col(df, "PAA flow")
    Fs, Foil = col(df, "Sugar feed rate"), col(df, "Oil flow")

    rows = []
    for b, g in df[df["group"].isin(["Recipe", "Operator"])].groupby("batch"):
        time = g[t].to_numpy(float)
        dt = np.diff(time, prepend=time[0])
        paa = pd.to_numeric(g[PAA], errors="coerce")
        ok = paa.notna().to_numpy()
        rows.append({
            "batch": b, "group": g["group"].iloc[0],
            "t_S_above_1_after_50h": first_time(time, g[S].to_numpy(float), S_LIMIT, T_START),
            "t_PAA_above_2000": first_time(time[ok], paa.to_numpy(float)[ok], PAA_LIMIT),
            "PAA_fed_L": round(float(np.sum(g[Fpaa].to_numpy(float) * dt)), 1),
            "sugar_fed_L": round(float(np.sum(g[Fs].to_numpy(float) * dt)), 0),
            "oil_fed_L": round(float(np.sum(g[Foil].to_numpy(float) * dt)), 1),
        })
    out = pd.DataFrame(rows).merge(peaks[["batch", "class", "peak_time_h", "final_kg"]], on="batch")
    out.to_csv(RESULTS / "failure_timing.csv", index=False)

    def order(r):
        a, p = r["t_S_above_1_after_50h"], r["t_PAA_above_2000"]
        if np.isnan(a) and np.isnan(p):
            return "neither"
        if np.isnan(p) or (not np.isnan(a) and a < p):
            return "S first"
        if np.isnan(a) or p < a:
            return "PAA first"
        return "same time"
    out["what_first"] = out.apply(order, axis=1)

    print("What happens first, per class:")
    print(pd.crosstab(out["class"].fillna("left out"), out["what_first"]).to_string())

    print("\nMean per class:")
    cols = ["t_S_above_1_after_50h", "t_PAA_above_2000", "peak_time_h", "PAA_fed_L", "sugar_fed_L", "oil_fed_L", "final_kg"]
    print(out.groupby(out["class"].fillna("left out"))[cols].mean().round(1).to_string())

    print("\nLow batches one by one:")
    low = out[out["class"] == "Low (<1,500 kg)"].sort_values("final_kg")
    print(low[["batch", "group"] + cols + ["what_first"]].to_string(index=False))

    r = np.corrcoef(out["PAA_fed_L"], out["final_kg"])[0, 1]
    same = out[(out["group"] == "Recipe") & (out["PAA_fed_L"].round(0) == 1744) & (out["sugar_fed_L"].round(0) == 17613)]
    print(f"\nRecipe batches with identical PAA and sugar feed (1,744 L, 17,613 L): n={len(same)}, "
          f"final penicillin {same['final_kg'].min():,.0f} to {same['final_kg'].max():,.0f} kg")
    print(f"\nCorrelation, PAA fed vs final penicillin (recipe + operator, n={len(out)}): r = {r:.2f}")
    print("\nSaved results/failure_timing.csv")
