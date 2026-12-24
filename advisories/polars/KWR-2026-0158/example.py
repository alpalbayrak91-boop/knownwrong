import polars as pl

s = pl.Series("x", [None, 1.0, 3.0, float("nan"), 5.0, 6.0, 7.0, 8.0, 9.0])
print(s.rolling_mean(3, min_samples=1).to_list())
