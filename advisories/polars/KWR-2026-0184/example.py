import polars as pl

s = pl.Series([[[]], [[1, 2]]], dtype=pl.List(pl.List(pl.Int64)))
print(s.list.agg(pl.element().explode()).to_list())
