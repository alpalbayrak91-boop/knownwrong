import polars as pl

df = pl.DataFrame({"x": pl.Series("x", ["a", "b"], dtype=pl.Categorical), "y": [1, 2]})
out = df.slice(1).sort("x")
print(out.select(pl.col("x").to_physical()).to_series().to_list())
