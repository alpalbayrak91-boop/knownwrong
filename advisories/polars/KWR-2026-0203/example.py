import polars as pl

scores = pl.DataFrame({"player": ["a", "b", "c", "d"], "score": [10, 50, 90, 100]})
ordered = scores.sort("score")
print(ordered.top_k(2, by="score"))
