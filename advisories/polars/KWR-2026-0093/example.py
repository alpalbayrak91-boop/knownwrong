import polars as pl

broken = pl.select(pl.lit(2**70) + pl.lit(1, dtype=pl.Int64)).item()
fixed = pl.select(
    pl.lit(2**70, dtype=pl.Int128) + pl.lit(1, dtype=pl.Int128)
).item()
print("broken:", broken)
print("fixed:", fixed)
assert fixed == 2**70 + 1
