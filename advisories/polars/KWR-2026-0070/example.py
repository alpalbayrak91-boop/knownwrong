import polars as pl

lookup = pl.DataFrame({"code": ["a", "b", "c"], "label": [102, 100, 101]})
events = pl.DataFrame({"code": ["a", "b", "a", "a", "b"]})
out = events.select(
    pl.col("code").replace_strict(lookup["code"], lookup["label"], default=-1).over("code").alias("mapped")
)
print(out["mapped"].to_list())
