from datetime import datetime
import polars as pl

events = pl.DataFrame({
    "t": [datetime(2024, 3, 1), datetime(2024, 3, 31), datetime(2024, 4, 1)],
})
out = events.rolling(index_column="t", period="28d", offset="-1mo").agg(pl.len())
print(out["len"].to_list())
