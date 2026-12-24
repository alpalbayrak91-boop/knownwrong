import polars as pl

scores = pl.DataFrame({
    "q1": [1.0, 9.0],
    "q2": [float("nan"), 9.0],
    "q3": [2.0, 9.0],
    "q4": [3.0, 9.0],
})
print(scores.select(pl.min_horizontal("q1", "q2", "q3", "q4")))
