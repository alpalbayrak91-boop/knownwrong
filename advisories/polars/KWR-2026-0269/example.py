import polars as pl

df = pl.DataFrame({"key": ["a", "a", "b"], "val": [b"x", b"y", b"z"]})
broken = df.group_by("key", maintain_order=True).agg(pl.col("val").arg_max())
fixed = df.group_by("key", maintain_order=True).agg(
    pl.int_range(pl.len()).filter(pl.col("val") == pl.col("val").max()).first().alias("val")
)
print("broken:", broken["val"].to_list())
print("fixed:", fixed["val"].to_list())
assert fixed["val"].to_list() == [1, 0]
