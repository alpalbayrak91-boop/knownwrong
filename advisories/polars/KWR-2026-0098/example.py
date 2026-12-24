import polars as pl

left = pl.LazyFrame({"a": [1, 0], "s": ["k", "k"]})
right = pl.LazyFrame({"a": [0, 1]})

result = left.join(right, on="a", maintain_order="left_right").slice(1, 1).collect()
print(result)
