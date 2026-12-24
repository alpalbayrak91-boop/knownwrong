from datetime import datetime
import polars as pl

s = pl.Series([datetime(2020, 1, 1, 10, 30), datetime(2020, 1, 1, 10, 45)]).sort()
out = s.dt.truncate(pl.Series(["1m", "1d"]))
print(out.min(), out.sort().to_list())
