import polars as pl

lf = pl.LazyFrame({"a": [0, 1], "repr": ["Zero", "One"], "fb": [0, 1]})
out = lf.select(pl.concat_str(["a", "repr"], separator=" - ").fill_null(pl.col("fb")).alias("label")).collect()
print(out)
