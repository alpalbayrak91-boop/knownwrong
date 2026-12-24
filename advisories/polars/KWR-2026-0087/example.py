import polars as pl

events = pl.LazyFrame({
    "user": ["u1", "u1", "u2"],
    "ts": [1, 2, 3],
    "subscribed": [True, False, True],
})
latest_active = events.sort("ts").unique(subset=["user"], keep="last").filter(pl.col("subscribed") == True).collect()
print(latest_active)
