import os
import pandas as pd

p = os.environ["LAB_S0002_INDEX"]
print("index:", p)
df = pd.read_csv(p, nrows=5)
print("columns:")
print(df.columns.tolist())
print("\nfirst rows:")
print(df.to_string())
