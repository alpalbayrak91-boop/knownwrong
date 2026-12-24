import polars as pl

lf = (
    pl.LazyFrame({"id": ["a", "b"], "qty": pl.Series([1, 2], dtype=pl.UInt32)})
    .with_columns((pl.col("qty") * -2).alias("delta"))
    .unique(subset=["id", "qty", "delta"], maintain_order=False)
)
print(lf.collect(engine="streaming").sort("id"))
