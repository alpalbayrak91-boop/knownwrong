import polars as pl

events = pl.LazyFrame({"user_id": [101, 102, 103, 104, 102, 105, 103, 106]})
latest_three = (
    events.unique(keep="last", maintain_order=True)
    .tail(3)
    .collect()
)
print(latest_three["user_id"].to_list())
