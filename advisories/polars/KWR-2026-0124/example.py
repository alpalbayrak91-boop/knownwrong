import polars as pl

lf = pl.LazyFrame({"id": ["u1", "u2", "u3"]})
group_a = ["u1"] + [f"a_{i}" for i in range(999)]
group_b = ["u2"] + [f"b_{i}" for i in range(999)]
out = pl.concat([lf.filter(pl.col("id").is_in(group_a)), lf.filter(pl.col("id").is_in(group_b))]).collect()
print(out["id"].to_list())
