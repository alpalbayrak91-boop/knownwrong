import pandas as pd

idx = pd.date_range("2020-12-28", periods=2, freq="1h")
print(pd.Series([0, 1], index=idx).to_json(date_format="iso"))
