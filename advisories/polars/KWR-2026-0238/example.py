import polars as pl

df = pl.DataFrame({"g": ["a", "a", "b", "a", "b", "b"], "x": [1.0, 2.0, 10.0, 3.0, 20.0, 30.0]})
ext = pl.struct(v=pl.col("x").cum_sum()).struct.with_fields(pl.field("v").abs().alias("abs_v"))
print(df.select("g", ext.over("g").alias("m")).unnest("m"))
