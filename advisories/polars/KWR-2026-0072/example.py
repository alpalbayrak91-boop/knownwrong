import polars as pl

src = pl.LazyFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
lf1 = src.map_batches(lambda df: df.select(pl.col("a").alias("x")), schema={"x": pl.Int64})
lf2 = src.map_batches(lambda df: df.select(pl.col("b").alias("y")), schema={"y": pl.Int64})
print(pl.concat([lf1, lf2], how="horizontal").collect().columns)
