import polars as pl

customers = pl.LazyFrame({"id": [1, 2, 3]})
opt_in = pl.LazyFrame({"id": [1, 2], "allow_email": [True, False]})
result = (
    customers.join(opt_in, on="id", how="left")
    .filter(pl.col("allow_email").fill_null(True))
    .collect()
)
print(result)
