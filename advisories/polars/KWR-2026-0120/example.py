import polars as pl

scores = pl.LazyFrame({"score": [10, 20, 30, 40]})
projected = scores.select(pl.first("score"), pl.col("score").alias("raw_score"))
count = projected.select(pl.len()).collect().item()
print(count)
