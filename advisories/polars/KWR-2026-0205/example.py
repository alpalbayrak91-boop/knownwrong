import polars as pl

s = pl.Series([0, 5, 8])
upper = pl.Series([None, 6, 7])
print(s.clip(lower_bound=2, upper_bound=upper).to_list())
