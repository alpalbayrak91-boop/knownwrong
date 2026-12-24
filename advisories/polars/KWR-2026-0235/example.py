import polars as pl

orders = pl.DataFrame({"order_id": [1, 2, 3], "amount": [10, 20, 30], "tier": [1, 0, 1]})
discounts = pl.DataFrame({"disc_id": [1, 2, 3], "min_amount": [5, 5, 25], "tier": [1, 0, 1]})
matched = orders.join_where(
    discounts,
    pl.col("amount") > pl.col("min_amount"),
    pl.col("tier_right").cast(pl.Int32) == 1,
)
print(matched.select("order_id", "disc_id").sort("order_id", "disc_id").rows())
