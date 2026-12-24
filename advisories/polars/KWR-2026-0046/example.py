import polars as pl

grades = pl.Series("grade", ["C", "A", "D", "B"], dtype=pl.Categorical)
print("top_k(2):", grades.top_k(2).to_list())
print("bottom_k(2):", grades.bottom_k(2).to_list())
