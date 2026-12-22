"""pandas: Series + DateOffset(milliseconds=...) drops the offset (GH#57529)."""
import datetime


def cases():
    return [
        ("add, 4 ms offset", True, {
            "ts": ["2000-01-01 00:00:00.012345678",
                   "2000-01-31 00:00:00.012345678",
                   "2000-02-29 00:00:00.012345678"],
            "offset": {"milliseconds": 4},
            "radd": False,
        }),
        ("radd, 4 ms offset", True, {
            "ts": ["2000-01-01 00:00:00.012345678",
                   "2000-01-31 00:00:00.012345678",
                   "2000-02-29 00:00:00.012345678"],
            "offset": {"milliseconds": 4},
            "radd": True,
        }),
        ("add, 250 ms offset", True, {
            "ts": ["2020-06-15 12:00:00.000000000",
                   "2020-06-15 12:00:00.500000000"],
            "offset": {"milliseconds": 250},
            "radd": False,
        }),
        ("add, seconds instead of milliseconds", False, {
            "ts": ["2000-01-01 00:00:00.012345678",
                   "2000-01-31 00:00:00.012345678"],
            "offset": {"seconds": 3},
            "radd": False,
        }),
        ("add, microseconds instead of milliseconds", False, {
            "ts": ["2000-01-01 00:00:00.012345678",
                   "2000-01-31 00:00:00.012345678"],
            "offset": {"microseconds": 4000},
            "radd": False,
        }),
        ("radd, seconds instead of milliseconds", False, {
            "ts": ["2000-01-01 00:00:00.012345678",
                   "2000-01-31 00:00:00.012345678"],
            "offset": {"seconds": 3},
            "radd": True,
        }),
    ]


def observed(p):
    import pandas as pd

    series = pd.Series(p["ts"], dtype="datetime64[ns]")
    offset = pd.DateOffset(**p["offset"])
    result = offset + series if p["radd"] else series + offset
    # Integer nanoseconds avoid isoformat's variable fractional-second precision.
    return [int(timestamp.value) for timestamp in result]


def expected(p):
    # DateOffset addition must apply every component; the issue's Expected
    # Behavior explicitly adds 4 ms. For these timezone-naive inputs, days,
    # seconds, milliseconds and microseconds are exact durations, so compute
    # in integer nanoseconds.
    kw = p["offset"]
    delta_ns = (
        kw.get("days", 0) * 86_400_000_000_000
        + kw.get("seconds", 0) * 1_000_000_000
        + kw.get("milliseconds", 0) * 1_000_000
        + kw.get("microseconds", 0) * 1_000
    )
    epoch = datetime.datetime(1970, 1, 1)
    result = []
    for text in p["ts"]:
        whole, fraction = text.split(".")
        dt = datetime.datetime.strptime(whole, "%Y-%m-%d %H:%M:%S")
        elapsed = dt - epoch
        base_ns = (
            (elapsed.days * 86400 + elapsed.seconds) * 1_000_000_000
            + int(fraction.ljust(9, "0"))
        )
        result.append(base_ns + delta_ns)
    return result
