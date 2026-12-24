import pandas as pd

a = pd.date_range("2020-01-31", periods=3, freq=pd.offsets.MonthEnd(2))
b = pd.date_range("2020-02-29", periods=3, freq=pd.offsets.MonthEnd(2))
print(a.intersection(b).strftime("%Y-%m-%d").tolist())
