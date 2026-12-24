import polars as pl

events = pl.DataFrame({
    "flags": [[None], [None, False], [True]],
})
print(events.with_columns(pl.col("flags").list.unique().alias("distinct_flags")))
