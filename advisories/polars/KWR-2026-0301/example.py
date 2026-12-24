import polars as pl

customers = pl.LazyFrame({"id": ["A", "B", "C", "D", "E"]})
scores = pl.Series("score", [10, 20, 30, 40, 50])
out = (
    customers.unique(maintain_order=True)
    .with_columns(pl.lit(scores).alias("score"))
    .unique()
    .collect()
    .sort("id")
)
print(out.to_dict(as_series=False))
