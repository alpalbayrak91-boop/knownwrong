import polars as pl

left = pl.LazyFrame({"k": [1, 0]})
right = pl.LazyFrame({"k": [0, 1], "w": [1, 2]})

result = left.join(right, on="k", maintain_order="left").head(1).sort("w").collect(engine="in-memory")
print(result)
