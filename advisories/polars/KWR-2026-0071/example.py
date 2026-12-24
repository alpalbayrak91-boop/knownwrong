import polars as pl

readings = pl.DataFrame({"temp": [1.0, 2.0, 3.0, 4.0]})
out = readings.with_columns(
    pl.col("temp").rolling_mean(
        window_size=3, weights=[0.1, 0.2, 0.7], min_samples=2, center=True
    ).alias("smoothed")
)
print(out)
