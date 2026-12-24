import polars as pl

scores = pl.DataFrame({"team": ["a", "a", "a", "b", "b", "b"], "pts": [10, 20, 30, 40, 50, 60]}).sort("pts")
top2_min = scores.group_by("team", maintain_order=True).agg(
    pl.col("pts").sort_by("pts", descending=True).head(2).min()
)
print(top2_min)
