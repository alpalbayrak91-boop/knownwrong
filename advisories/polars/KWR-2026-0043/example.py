import polars as pl

lf = pl.LazyFrame({"q1": [10, 20], "q2": [30, 40]})
out = lf.select(pl.concat([pl.col("q1"), pl.col("q2")])).collect(engine="streaming")
print(out.to_series().to_list())
