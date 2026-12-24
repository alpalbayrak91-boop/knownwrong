from datetime import datetime
import polars as pl

dates = [datetime(1969, 12, 31, 23, 59, 59, 999001), datetime(1970, 1, 1, 0, 0, 0, 1)]
s = pl.Series("t", dates, dtype=pl.Datetime("ms"))
print(s.to_list())
