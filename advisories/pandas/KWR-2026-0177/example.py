import pandas as pd

idx = pd.to_datetime(["2024-01-01 09:00:00", "2024-01-01 09:00:20", "2024-01-01 09:00:40"])
clicks = pd.Series([10, 20, 30], index=idx)
print(clicks.rolling("90s", center=True).sum().tolist())
