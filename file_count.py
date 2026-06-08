import os
import pandas as pd

p = os.environ["LAB_S0002_INDEX"]
usecols = None
df = pd.read_csv(p, usecols=usecols)
print("shape:", df.shape)
print("columns:", df.columns.tolist())

for col in ["raw_file_path", "subject_id", "session_id", "report_path", "is_bad_epoch", "epoch_idx"]:
    if col in df.columns:
        print(col, "non-null:", df[col].notna().sum(), "unique:", df[col].nunique())

if "raw_file_path" in df.columns:
    print("\nraw_file_path examples:")
    print(df["raw_file_path"].head(10).to_string(index=False))

if "report_path" in df.columns:
    print("\nreport_path examples:")
    print(df["report_path"].head(10).to_string(index=False))
