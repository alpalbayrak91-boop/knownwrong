import polars as pl

ledger = pl.LazyFrame({
    "account": ["checking", "checking", "checking"],
    "day": [3, 1, 2],
    "amount": [50, 100, -20],
})
running_total = ledger.sort("day").group_by("account").agg(pl.col("amount").cum_sum().sum()).collect()
print(running_total)
