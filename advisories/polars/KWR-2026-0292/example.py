import polars as pl

schema = {"a": pl.Float64, "b": pl.Float64}
lf = pl.LazyFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [90.0, 80.0, 70.0, 60.0, 50.0]}, schema=schema)
out = (
    lf.group_by("a", maintain_order=True)
    .map_groups(lambda df: df * 2.0, schema=schema)
    .head(3)
    .collect()
)
print(out)
