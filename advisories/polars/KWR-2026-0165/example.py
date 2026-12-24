import polars as pl

left = pl.LazyFrame({"k": pl.Series([2, 1], dtype=pl.Int32), "s": ["a", "b"]})
right = pl.LazyFrame({"k": pl.Series([1], dtype=pl.Int64), "x": ["c"], "y": ["d"]})
out = left.join(right, on="k", how="full", coalesce=True).unique().collect()
print(sorted(out.rows(), key=repr))
