import polars as pl

df = pl.DataFrame({"g": [1, 2, 3, 4], "keep": [True, False, True, False]}).with_columns(v=pl.lit(5))
v = df.group_by("g", maintain_order=True).agg(pl.col("v").filter("keep").first())["v"]
print(v.max(), v.n_unique())
