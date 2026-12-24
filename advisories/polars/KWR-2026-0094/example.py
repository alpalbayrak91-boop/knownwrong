import polars as pl

left = pl.LazyFrame({"a": [1, 2]})
right = pl.LazyFrame({"a": [1]})
out = left.join_where(right, pl.col("a") == (pl.col("a_right") + 1)).collect()
print(out.rows())
