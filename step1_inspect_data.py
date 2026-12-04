"""Step 1: inspect the IndPenSim data file before any modelling.

Reads only the process columns (skips the ~2,200 Raman spectrum columns), splits the
file into batches where time resets to zero, and reports what each batch contains.

Usage:  python step1_inspect_data.py
Needs:  the IndPenSim CSV in the folder data/ (any file name ending in .csv)
Output: printed summary and results/batch_overview.csv
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data")
files = sorted(DATA_DIR.glob("*.csv"))
if not files:
    raise SystemExit("No CSV file in data/. Move the IndPenSim CSV into the data folder first.")
path = max(files, key=lambda f: f.stat().st_size)          # the large main file
print(f"Reading {path.name} ({path.stat().st_size / 1e9:.2f} GB) ...")

# Header only, to see all column names without loading the data
header = pd.read_csv(path, nrows=0).columns
is_raman = [c for c in header if c.strip().replace(".", "", 1).isdigit()]
process_cols = [c for c in header if c not in is_raman]
print(f"{len(header)} columns: {len(process_cols)} process variables, {len(is_raman)} Raman wavelengths\n")
print("Process columns:")
for i, col in enumerate(process_cols):
    print(f"  {i:2d}  {col}")

df = pd.read_csv(path, usecols=process_cols, low_memory=False)
print(f"\n{len(df):,} rows loaded")

# Batches: a new batch starts where time drops back (time resets to its first value)
time_col = next(c for c in process_cols if c.lower().startswith("time"))
new_batch = df[time_col].diff() < 0
df["batch"] = new_batch.cumsum() + 1
print(f"Time column: '{time_col}'. Batches found by time reset: {df['batch'].nunique()}")

# Overview per batch, using whichever of these columns exist
def find(word):
    hits = [c for c in process_cols if word.lower() in c.lower()]
    return hits[0] if hits else None

cols = {"penicillin": find("Penicillin concentration(P:"), "volume": find("Vessel Volume"),
        "fault": find("Fault reference"), "control": find("Control_ref")}
print("Columns used for the overview:", cols)

rows = []
for b, g in df.groupby("batch"):
    row = {"batch": b, "rows": len(g), "duration_h": round(g[time_col].iloc[-1] - g[time_col].iloc[0], 1)}
    if cols["penicillin"]:
        row["final_P_g_L"] = round(g[cols["penicillin"]].iloc[-1], 2)
    if cols["volume"]:
        row["final_V_L"] = round(g[cols["volume"]].iloc[-1])
    if cols["fault"]:
        row["any_fault"] = bool((g[cols["fault"]] != 0).any())
    if cols["control"]:
        row["control_ref"] = g[cols["control"]].mode().iloc[0]
    rows.append(row)

overview = pd.DataFrame(rows)
Path("results").mkdir(exist_ok=True)
overview.to_csv("results/batch_overview.csv", index=False)
print("\nFirst and last batches:")
print(pd.concat([overview.head(5), overview.tail(5)]).to_string(index=False))
print("\nSaved results/batch_overview.csv")
