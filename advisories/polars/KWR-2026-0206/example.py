import polars as pl

df = pl.DataFrame({
    "region": ["north", "south", "south", "south"],
    "score": [1, 2, 0, None],
})
grouped = df.sort("score").group_by("region", maintain_order=True).agg(
    pl.col("score").max().alias("max_score")
)
print(grouped.sort("max_score", descending=True).to_dict(as_series=False))
