import polars as pl

prices = pl.DataFrame({"amount": ["1.2", "2.04", "3.05"]})
print(prices.with_columns(pl.col("amount").str.to_decimal()))
