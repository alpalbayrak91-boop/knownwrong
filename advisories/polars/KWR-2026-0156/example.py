import polars as pl

df = pl.DataFrame({"id": [0, 1, 2], "tags": [[1, 2], [3, 4], [5, 6]]})
masked = df.with_columns(
    pl.when(pl.col("id") == 1).then(None).otherwise(pl.col("tags")).alias("tags")
)
print(masked.write_ndjson())
