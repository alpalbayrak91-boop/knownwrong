import polars as pl

events = pl.DataFrame({"group": ["a", "a", "a", "b", "b", "a"]})
out = events.with_columns(pl.lit(1).cum_sum().over("group").alias("running"))
print(out)
