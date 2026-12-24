import polars as pl

left = pl.LazyFrame({"id": [1, 2, 3], "name": ["ann", "bob", "cy"]})
right = pl.LazyFrame({"id": [7, 8, 9], "id_right": [1, 2, 7], "score": [5, 6, 0]})

result = left.join(right, left_on="id", right_on="id_right").collect()
print(result)
