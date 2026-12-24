import polars as pl

i128_min = -(1 << 127)
values = [i128_min, i128_min - 1, i128_min - (1 << 74), i128_min - (1 << 74) - 1]
s = pl.Series(values, dtype=pl.Int128, strict=False)
print(s.to_list())
