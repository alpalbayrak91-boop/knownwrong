import polars as pl

df = pl.DataFrame({
    "segment": ["low", "low", "low", "mid", "mid", "mid", "high", "high", "high"],
    "latency": [10.0, 20.0, 30.0, 10.0, 20.0, 30.0, 10.0, 20.0, 30.0],
    "target_q": [0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0],
})
out = df.group_by("segment", maintain_order=True).agg(
    pl.col("latency").quantile(pl.col("target_q").first()).alias("p")
)
print(out.to_dict(as_series=False))
