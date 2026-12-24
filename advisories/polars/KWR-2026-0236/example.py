import polars as pl

samples = pl.DataFrame({
    "id": ["a", "b"],
    "tags": [["s1", "s2", "s3"], ["s2", "s3", "s4"]],
})
pairs = samples.join(samples, how="cross", suffix="_2").filter(pl.col("id") < pl.col("id_2"))
print(pairs.with_columns(pl.col("tags").list.set_intersection("tags_2").alias("overlap")))
