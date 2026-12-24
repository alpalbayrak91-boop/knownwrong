import pandas as pd

s = pd.Series(pd.DatetimeIndex(["2020-01-01", "2021-06-15"]).astype("datetime64[s]"))
print(s.max().isoformat())
