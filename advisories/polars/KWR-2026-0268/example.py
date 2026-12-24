import polars as pl

orders = pl.DataFrame({"order_id": [1], "ts": [10.0], "desk": [0]})
quotes = pl.DataFrame({"quote_id": [100, 101], "ts": [9.0, None], "desk": [None, 0]})
matched = orders.join_asof(quotes, on="ts", by="desk", strategy="nearest", check_sortedness=False)
print(matched["quote_id"].to_list())
