import polars as pl

schedules = pl.DataFrame({"slot": ["P 17:00", "P 17:00-20:00", "P 20:00"]})
print(schedules.select(pl.col("slot").str.starts_with("P")))
