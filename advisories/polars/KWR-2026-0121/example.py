import polars as pl

sales = pl.DataFrame({"units": [1.0, 2.0, 3.0, 4.0, 5.0]})
out = sales.with_columns(
    pl.col("units").rolling_mean(
        window_size=2, weights=[1.0, 2.0], min_samples=1
    ).alias("wma")
)
print(out)
