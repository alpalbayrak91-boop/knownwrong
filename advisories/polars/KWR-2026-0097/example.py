import polars as pl

orders = pl.LazyFrame({"amount": [12.5, 40.0, 18.0, 99.0]})
summary = orders.select(first_amount=pl.col("amount").first(), total_rows=pl.len()).collect()
print(summary.to_dicts())
