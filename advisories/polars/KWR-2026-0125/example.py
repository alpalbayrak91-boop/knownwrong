import polars as pl

codes = pl.Series("code", ["A-900", "B-100", "C-500"]).sort()
suffix = codes.str.slice(2)
print("min:", suffix.min())
print("sorted:", suffix.sort().to_list())
