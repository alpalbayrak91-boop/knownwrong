import pandas as pd

idx = pd.date_range("2020-01-01", freq="MS", periods=4)
print(idx.is_year_start.tolist(), idx.is_quarter_start.tolist())
