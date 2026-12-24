import polars as pl

tags = pl.Series("tags", [["alpha", "beta"], ["gamma"]])
roundtripped = pl.Series("tags", tags.to_arrow())
print(roundtripped.to_list())
