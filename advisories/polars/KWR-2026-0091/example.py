import polars as pl

acc = pl.DataFrame()
batch = pl.DataFrame({"id": [1, 2, 3], "val": [10, 20, 30]})
acc = acc.vstack(batch)
print(acc.shape, len(acc))
