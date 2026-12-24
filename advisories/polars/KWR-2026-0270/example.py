import polars as pl

orders = pl.DataFrame({"amount": [30, 50, 70]})
out = orders.sql(
    "SELECT (amount >= 50) AS large, COUNT(*) AS n "
    "FROM self GROUP BY (amount >= 50) ORDER BY n"
)
print(out)
