import polars as pl

df = pl.DataFrame({
    "drop": [True, False],
    "pt": [{"x": 1, "y": 2}, {"x": 3, "y": 4}],
})
# Affected releases invert validity: row 0 becomes {null, null} and row 1 becomes null:
print(df.select(pl.when(pl.col("drop")).then(None).otherwise(pl.col("pt"))).to_dict(as_series=False))
# Workaround: invert the predicate and swap branches:
print(df.select(pl.when(~pl.col("drop").fill_null(False)).then(pl.col("pt")).otherwise(None)).to_dict(as_series=False))
