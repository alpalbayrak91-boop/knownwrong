import polars as pl

skills = pl.DataFrame({
    "alice": [["sql", "python", "go"], ["rust"]],
    "bob": [["python", "java"], ["rust", "go"]],
    "required": [["sql", "python"], ["go"]],
})
print(skills.select(pl.col("alice", "bob").list.set_intersection("required")))
