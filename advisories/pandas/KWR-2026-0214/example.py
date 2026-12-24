import pandas as pd

idx = pd.date_range("2020-01-31 00:00", periods=72, freq="1h")
s = pd.Series(1, index=idx)
print(s.resample("B", closed="right").sum())
