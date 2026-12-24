import polars as pl

df = pl.DataFrame({"group": ["A"], "price": [456]})
print(df.group_by("group").agg(pl.col("price").slice(1, 2).first()))
