import polars as pl

s = pl.Series("latency_ms", [10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
print(s.rolling_quantile(0.9, window_size=10)[-1])
