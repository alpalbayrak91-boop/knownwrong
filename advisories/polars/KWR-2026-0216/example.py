import polars as pl

orders = pl.DataFrame({
    "customer": [1, 1, 2],
    "item": ["A", "B", "C"],
    "price": [31, 21, 32],
})
out = orders.group_by("customer", maintain_order=True).agg(
    second_cheapest=pl.col("item").sort_by("price").slice(1, 1).first()
)
print(out)
