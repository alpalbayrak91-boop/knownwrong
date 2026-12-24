import tempfile
from pathlib import Path
import polars as pl

with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "events.parquet"
    pl.DataFrame({"id": [f"v{i}" for i in range(130)]}).write_parquet(path)
    targets = ["v1", "v2", "v3", "v4", "v5"]
    # Affected releases drop the first four targets and return only ["v5"]:
    print(pl.scan_parquet(path).filter(pl.col("id").is_in(targets)).collect()["id"].to_list())
    # Workaround: disable predicate pushdown:
    print(pl.scan_parquet(path).filter(pl.col("id").is_in(targets)).collect(predicate_pushdown=False)["id"].to_list())
