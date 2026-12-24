import polars as pl

events = pl.DataFrame({"raw": ["2024-01-01", "2025-06-03"]})
print(
    events.with_columns(
        pl.col("raw").str.strptime(pl.Datetime(time_unit="ns"), "%Y-%m-%d", exact=False, strict=False)
    )
)
