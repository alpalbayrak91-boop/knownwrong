"""Six float32 calendar fields can make to_datetime round YYYYMMDD to a neighboring day."""
from datetime import datetime, timezone


def cases():
    return [
        ("float32, odd day 7", True,
         {"dtype": "float32", "rows": [[2024, 1, 7, 11, 42, 13]]}),
        ("float32, odd day 19", True,
         {"dtype": "float32", "rows": [[2024, 9, 19, 11, 54, 20]]}),
        ("float32, odd day 17", True,
         {"dtype": "float32", "rows": [[2024, 9, 17, 1, 22, 0]]}),
        ("float32, odd day 15", True,
         {"dtype": "float32", "rows": [[2024, 6, 15, 12, 27, 30]]}),
        ("float32, even day 24 is representable", False,
         {"dtype": "float32", "rows": [[2024, 1, 24, 21, 59, 55]]}),
        ("float32, even day 26 is representable", False,
         {"dtype": "float32", "rows": [[2024, 9, 26, 23, 58, 26]]}),
        ("float64, same odd day 7", False,
         {"dtype": "float64", "rows": [[2024, 1, 7, 11, 42, 13]]}),
        ("int64, same odd day 19", False,
         {"dtype": "int64", "rows": [[2024, 9, 19, 11, 54, 20]]}),
    ]


def observed(p):
    import pandas as pd

    frame = pd.DataFrame(
        p["rows"],
        columns=["year", "month", "day", "hour", "minute", "second"],
    ).astype(p["dtype"])
    result = pd.to_datetime(frame, utc=True)
    return [timestamp.isoformat() for timestamp in result]


def expected(p):
    # pandas documents this input as "Assembling a datetime from multiple
    # columns of a DataFrame". The intended integral calendar fields therefore
    # define the timestamp directly; the old implementation's float32 rounding
    # of their combined YYYYMMDD integer must not be reproduced here.
    result = []
    for year, month, day, hour, minute, second in p["rows"]:
        timestamp = datetime(
            int(year), int(month), int(day),
            int(hour), int(minute), int(second),
            tzinfo=timezone.utc,
        )
        result.append(timestamp.isoformat())
    return result
