import polars as pl

lf = (
    pl.LazyFrame({"a": [1, 1, None, 2, 3]})
    .select(pl.col("a").value_counts())
    .unnest("a")
)
print(lf.filter(pl.col("a").is_null()).collect())
