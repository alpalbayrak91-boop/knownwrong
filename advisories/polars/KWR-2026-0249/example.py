import polars as pl

prices = pl.LazyFrame({"day": [3, 2, 1], "ticker": ["ACME", "ACME", "BETA"]})
latest = prices.sort("day").unique(["ticker"], keep="last").sort("day").collect()
print(latest.to_dict(as_series=False))
