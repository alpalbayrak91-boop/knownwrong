import polars as pl

events = pl.LazyFrame({"user": ["u1", "u2", "u3", "u4"]})
total = events.group_by(pl.lit("all")).agg(pl.len()).collect(engine="streaming")
print(total)
