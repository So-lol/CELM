import os
import pandas as pd

idx = pd.read_csv(os.environ["LAB_S0002_INDEX"], usecols=["report_path"])
reports = (
    idx["report_path"]
    .dropna()
    .map(lambda p: os.path.basename(str(p)))
    .drop_duplicates()
    .sort_values()
)

out = os.path.join(os.environ["CELM_FULL_ROOT"], "s0002_matched_report_names.txt")
reports.to_csv(out, index=False, header=False)

print("matched report count:", len(reports))
print("saved:", out)