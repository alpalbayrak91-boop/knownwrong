import polars as pl

sales = pl.DataFrame({"day": [3, 1, 4, 2], "amount": [30, 10, 40, 20]})
out = sales.sql(
    "SELECT day, amount, COUNT(amount) OVER (ORDER BY day ASC) AS running_n "
    "FROM self"
)
print(out)
