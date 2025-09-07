import pandas as pd
import json
from pathlib import Path

# File paths
RAW_CSV = "data/raw/finale.csv"
OUT_CSV = "data/processed/helpdesk_clean.csv"
ACTIVITY_VOCAB_JSON = "mappings/activity_vocab.json"
CASE_MAP_JSON = "mappings/case_map.json"

# Set to 0 if you want IDs to start at 0 (good for ML),
# or 1 if you want them to start at 1 (more human-readable).
ACTIVITY_ID_START = 0


def pick_col(df, candidates, required=True):
    """
    Helper: returns the first matching column name from the DataFrame.
    Tries a list of possible names since logs don’t always use the same labels.
    """
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    if required:
        raise ValueError(f"Could not find any of {candidates} in {list(df.columns)}")
    return None


# Load the raw dataset
df = pd.read_csv(RAW_CSV)

# Try to detect the case, activity, and timestamp columns
case_col = pick_col(df, ["case:concept:name", "Case ID", "case_id", "CaseID", "case", "Case"])
act_col  = pick_col(df, ["concept:name", "Activity", "activity", "act", "event", "Event"])
ts_col   = pick_col(df, ["time:timestamp", "Complete Timestamp", "complete_timestamp",
                         "Timestamp", "time", "Start Timestamp", "start_timestamp"])

# Standardize the columns we care about
df_std = pd.DataFrame({
    "CaseID_raw": df[case_col].astype(str),
    "Activity": df[act_col].astype(str),
    # Parse timestamps → force UTC → then drop the timezone info
    "CompleteTimestamp": pd.to_datetime(df[ts_col], errors="coerce", utc=True).dt.tz_localize(None)
})

# Drop any rows that are missing key info
before = len(df_std)
df_std = df_std.dropna(subset=["CompleteTimestamp", "Activity", "CaseID_raw"])
after = len(df_std)
print(f"Dropped {before - after} rows because of missing values.")

# Normalize CaseID → turn them into consecutive integers starting from 1
# (instead of strings like "Case 334")
stripped = df_std["CaseID_raw"].str.replace(r"^Case\s+", "", regex=True)
codes, uniques = pd.factorize(stripped, sort=True)
case_id_int = codes + 1
df_std["CaseID"] = case_id_int

# Save mapping from original IDs → new integer IDs
case_map = {str(u): int(i) for u, i in zip(uniques, range(1, len(uniques) + 1))}
Path(CASE_MAP_JSON).write_text(json.dumps(case_map, ensure_ascii=False, indent=2), encoding="utf-8")

# Build activity → ID mapping (sorted so it’s always stable)
activities = sorted(df_std["Activity"].unique())
offset = int(ACTIVITY_ID_START)
act2id = {a: i + offset for i, a in enumerate(activities)}
df_std["ActivityID"] = df_std["Activity"].map(act2id).astype(int)

# Save activity vocabulary as JSON
Path(ACTIVITY_VOCAB_JSON).write_text(json.dumps(act2id, ensure_ascii=False, indent=2), encoding="utf-8")

# Final cleaned dataset with just the essentials
df_final = df_std[["CaseID", "ActivityID", "CompleteTimestamp"]].copy()

# Sort by case and timestamp so everything is in order
df_final = df_final.sort_values(["CaseID", "CompleteTimestamp"]).reset_index(drop=True)

# Save cleaned CSV
df_final.to_csv(OUT_CSV, index=False)

print("✅ Cleaned data saved to", OUT_CSV)
print("✅ Activity mapping saved to", ACTIVITY_VOCAB_JSON)
print("✅ CaseID mapping saved to", CASE_MAP_JSON)
print(df_final.head(10))
