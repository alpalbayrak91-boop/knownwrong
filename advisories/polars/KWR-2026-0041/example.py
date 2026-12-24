from datetime import date
import polars as pl

s = pl.Series("d", [date(1677, 9, 21), date(2262, 4, 12)])
print(s.cast(pl.Datetime("ns"), strict=False).to_list())
