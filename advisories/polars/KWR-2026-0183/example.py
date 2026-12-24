import polars as pl

df = pl.DataFrame({
    "letters": ["d", "c", "c", "a", "c", "a", "b"],
    "nrs": [None, 1, 2, 3, 4, 5, 6],
})
out = df.group_by("letters", maintain_order=True).agg(pl.col("nrs").drop_nulls().tail(1)).sort("letters")
print(out.to_dict(as_series=False))
