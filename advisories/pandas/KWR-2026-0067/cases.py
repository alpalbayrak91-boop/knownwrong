"""pandas to_json misreads non-nanosecond DatetimeIndex values in ISO and epoch output."""
import json
from datetime import datetime


def cases():
    return [
        ("us index, iso", True, {"ts": "2023-01-01T11:22:33.123456", "unit": "us", "date_format": "iso"}),
        ("s index, iso", True, {"ts": "2023-01-01T11:22:33", "unit": "s", "date_format": "iso"}),
        ("ms index, iso", True, {"ts": "2021-06-15T08:00:00.250", "unit": "ms", "date_format": "iso"}),
        ("us index, epoch", True, {"ts": "2023-01-01T11:22:33.123456", "unit": "us", "date_format": "epoch"}),
        ("s index, epoch", True, {"ts": "2023-01-01T11:22:33", "unit": "s", "date_format": "epoch"}),
        ("ns index, iso", False, {"ts": "2023-01-01T11:22:33.123456", "unit": "ns", "date_format": "iso"}),
        ("ns index, epoch with fractional seconds", False, {"ts": "2023-01-01T11:22:33.123456", "unit": "ns", "date_format": "epoch"}),
        ("ns index, epoch with whole seconds", False, {"ts": "2023-01-01T11:22:33", "unit": "ns", "date_format": "epoch"}),
    ]


def observed(p):
    import pandas as pd
    idx = pd.DatetimeIndex([p["ts"]]).astype("datetime64[%s]" % p["unit"])
    df = pd.DataFrame({"testcol": [12]}, index=idx)
    return json.loads(df.to_json(date_format=p["date_format"]))


def expected(p):
    ts = p["ts"]
    if p["date_format"] == "iso":
        # The to_json documentation defines date_format='iso' as "ISO8601".
        # Its naive-label representation here is YYYY-MM-DDTHH:MM:SS.mmm:
        # exactly three fractional digits, with sub-millisecond digits omitted.
        base, _, fraction = ts.partition(".")
        key = base + "." + (fraction + "000")[:3]
    else:
        # With date_format='epoch' and the default date_unit='ms', the key is
        # the integer number of milliseconds since 1970-01-01.  Naive datetime
        # subtraction supplies the calendar arithmetic without another package.
        delta = datetime.fromisoformat(ts) - datetime(1970, 1, 1)
        milliseconds = (
            (delta.days * 86400 + delta.seconds) * 1000
            + delta.microseconds // 1000
        )
        key = str(milliseconds)
    return {"testcol": {key: 12}}
