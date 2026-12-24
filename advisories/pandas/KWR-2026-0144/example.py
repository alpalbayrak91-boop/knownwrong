import pandas as pd

idx = pd.date_range("2023-01-01 09:00:00", periods=5, freq="1s").as_unit("s")
s = pd.Series([1, 2, 3, 4, 5], index=idx)
print(s.rolling("2s").sum().tolist())
