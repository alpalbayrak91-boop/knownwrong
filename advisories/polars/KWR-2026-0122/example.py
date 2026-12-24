import polars as pl

left = pl.LazyFrame({"a": [0, 1, 2, 16]})
right = pl.LazyFrame({"b": [0, 1, 2, 16]})
out = left.join_where(right, pl.col("a") == pl.len()).collect(engine="in-memory")
print(sorted(out.rows()))
