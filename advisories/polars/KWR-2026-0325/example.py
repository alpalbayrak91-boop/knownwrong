import tempfile, os
import polars as pl

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "events.csv")
    pl.DataFrame({"id": [1, 2, 3]}).write_csv(path)
    out = pl.scan_csv(path).select(pl.len().alias("total_events")).collect()
    print(out.columns)
