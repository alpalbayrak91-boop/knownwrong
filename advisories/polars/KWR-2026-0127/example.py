import polars as pl

s = pl.Series("revenue", [100, 200, 300])
print(s.slice(-5).to_list())
