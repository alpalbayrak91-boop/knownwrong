import os
import tempfile
import polars as pl

with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "events.parquet")
    pl.DataFrame({"event_id": range(30)}).write_parquet(path, row_group_size=10)
    out = pl.scan_parquet(path).with_row_index().slice(15, 5).collect()
    print(out)
