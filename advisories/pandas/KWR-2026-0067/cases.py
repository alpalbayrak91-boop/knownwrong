"""pandas to_json mis-scales non-nanosecond DatetimeIndex values in epoch output."""
import json
from datetime import datetime


def cases():
    return [
        ("us index, epoch", True, {"ts": "2023-01-01T11:22:33.123456", "unit": "us"}),
        ("s index, epoch", True, {"ts": "2023-01-01T11:22:33", "unit": "s"}),
        ("ms index, epoch", True, {"ts": "2021-06-15T08:00:00.250", "unit": "ms"}),
        ("ns index, same microsecond timestamp", False, {"ts": "2023-01-01T11:22:33.123456", "unit": "ns"}),
        ("ns index, same whole-second timestamp", False, {"ts": "2023-01-01T11:22:33", "unit": "ns"}),
        ("ns index, same millisecond timestamp", False, {"ts": "2021-06-15T08:00:00.250", "unit": "ns"}),
    ]


def observed(p):
    import pandas as pd

    # Constructing from the ndarray lets old releases coerce the index to ns,
    # while releases with non-nanosecond support preserve the requested unit.
    base = pd.DatetimeIndex([p["ts"]])
    values = base.values.astype("datetime64[%s]" % p["unit"])
    idx = pd.Index(values)
    df = pd.DataFrame({"testcol": [12]}, index=idx)
    return json.loads(df.to_json(date_format="epoch"))


def expected(p):
    # to_json documents date_format="epoch" as "epoch milliseconds"; with the
    # default date_unit="ms", each key is therefore the integer number of
    # milliseconds since 1970-01-01. Standard-library datetime subtraction
    # supplies the calendar arithmetic and truncates sub-millisecond digits.
    delta = datetime.fromisoformat(p["ts"]) - datetime(1970, 1, 1)
    milliseconds = (
        (delta.days * 86400 + delta.seconds) * 1000
        + delta.microseconds // 1000
    )
    return {"testcol": {str(milliseconds): 12}}
