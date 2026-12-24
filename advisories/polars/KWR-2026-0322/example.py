import tempfile
from pathlib import Path
import polars as pl

with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "urls.parquet"
    vals = [f"ab{i:04d}:" + "x" * 57 for i in range(200)] + ["ab"] * 5
    pl.DataFrame({"uri": vals}).write_parquet(path, data_page_size=4096)
    # Affected releases prune the row group and return 0 rows:
    print(pl.scan_parquet(path).filter(pl.col("uri") == "ab").collect().height)
    # Workaround: disable statistics-based pruning:
    print(pl.scan_parquet(path, use_statistics=False).filter(pl.col("uri") == "ab").collect().height)
