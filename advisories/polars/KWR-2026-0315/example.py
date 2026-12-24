import tempfile
from pathlib import Path
import polars as pl

with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "sales.csv"
    path.write_text("store,units\n10,25\n20,40\n")
    lf = pl.scan_csv(path).with_row_index("row_id")
    # Affected releases duplicate row_id and shift CSV values right by one column:
    print(lf.collect(streaming=True))
    # Workaround: collect without streaming:
    print(lf.collect())
