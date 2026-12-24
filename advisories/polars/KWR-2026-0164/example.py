import polars as pl

orders = pl.LazyFrame({"region": ["west", "west", "east", "east"], "amount": [10, 1, 100, -20]})
result = (
    orders.with_columns(pl.col("amount").sum().over("region").alias("region_total"), pl.lit("all").alias("region"))
    .filter(pl.col("region") == "all")
    .collect()
)
print(result)
