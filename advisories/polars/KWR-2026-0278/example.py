from datetime import date
import polars as pl

s = pl.Series("t", [date(1, 1, 1), date(1969, 12, 31), date(2000, 5, 5), date(9999, 12, 31)]).sort()
out = s.cast(pl.Datetime("ns"), strict=False)
print(out.min(), out.max(), out.n_unique())
