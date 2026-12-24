import polars as pl

sales = pl.DataFrame({"store": ["north", "north", "south"], "channel": ["web", None, None], "revenue": [100, 250, 400]})
summary = sales.pivot(on="channel", index="store", values="revenue", aggregate_function="sum")
print(summary.to_dict(as_series=False))
