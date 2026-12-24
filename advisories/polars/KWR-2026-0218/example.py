import polars as pl

left = pl.LazyFrame({"a": [1, 0, 1, 0], "v": [10, 20, 30, 40]})
right = pl.LazyFrame({"a": [0, 1, 0], "jx": [9, 8, 7]})
out = left.join(right, on="a", how="full", maintain_order="left_right").head(3).collect()
print(out["v"].to_list(), out["jx"].to_list())
