import polars as pl

df = pl.DataFrame({"g": [1, 1, 1, 1], "day": [4, 3, 2, 1], "sales": [10, 20, 30, 40]}).sort("g")
print(df.with_columns(pl.col("sales").cum_sum().over("g", order_by="day").alias("running")))
