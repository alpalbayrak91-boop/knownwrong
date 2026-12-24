import polars as pl

left = pl.LazyFrame({"l_id": ["L1"], "l_val": [1]})
right = pl.LazyFrame({"r_id": ["L2"], "r_val": [2]})
vip = ["L1", "L2"]
res = (
    left.join(right, how="cross")
    .filter(pl.col("l_id").is_in(vip) == pl.col("r_id").is_in(vip))
    .select("l_id", "r_id", "l_val", "r_val")
    .collect(engine="streaming")
)
print(res.columns)
