import polars as pl

df = pl.DataFrame({"items": [[10, 11], [20, 21]]})
df = pl.concat([df, df.slice(1, 1)], rechunk=False)
print(df.select(pl.col("items").list.eval(pl.element().first())))
