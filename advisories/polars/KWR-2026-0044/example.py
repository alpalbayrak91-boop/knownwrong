import polars as pl

sales = pl.DataFrame({"store": ["A", "A", "A"], "amount": [10, 20, None]})
print(sales.group_by("store").agg(pl.col("amount").cum_sum().count().alias("n")))
