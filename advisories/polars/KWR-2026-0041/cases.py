"""polars: Date -> Datetime('ns') silently wraps around for dates outside the ns range."""
from datetime import date, datetime, timedelta

# Nanosecond timestamps are signed 64-bit integers counting from 1970-01-01.
# The representable range is 1677-09-21 00:12:43.145224192 .. 2262-04-11 23:47:16.854775807,
# so whole dates 1677-09-22 .. 2262-04-11 fit, and anything outside overflows.
EPOCH = date(1970, 1, 1)
NS_MIN = -(2 ** 63)
NS_MAX = 2 ** 63 - 1


def cases():
    return [
        ("below ns range", True, {"d": (1677, 9, 21), "unit": "ns"}),
        ("above ns range", True, {"d": (2262, 4, 12), "unit": "ns"}),
        ("far above ns range", True, {"d": (3000, 1, 1), "unit": "ns"}),
        ("lower ns limit", False, {"d": (1677, 9, 22), "unit": "ns"}),
        ("upper ns limit", False, {"d": (2262, 4, 11), "unit": "ns"}),
        ("below ns range but microsecond unit fits", False, {"d": (1677, 9, 21), "unit": "us"}),
    ]


def observed(p):
    import polars as pl
    d = date(*p["d"])
    s = pl.Series([d]).cast(pl.Datetime(p["unit"]))
    return s[0].isoformat()


def expected(p):
    # A Date is midnight of that day; casting to Datetime keeps the same calendar day
    # and time 00:00:00. The only question is whether the value is representable in the
    # target unit's signed 64-bit count since 1970-01-01.
    d = date(*p["d"])
    per_second = {"ns": 10 ** 9, "us": 10 ** 6, "ms": 10 ** 3}[p["unit"]]
    ticks = (d - EPOCH).days * 86400 * per_second
    if not (NS_MIN <= ticks <= NS_MAX):
        # Out of range: the correct behaviour is to refuse the cast, not to return a date.
        return "overflow"
    return datetime(d.year, d.month, d.day).isoformat()


def same(a, b):
    # On the fixed release an out-of-range cast raises, so observed() cannot return a
    # value there; the harness only compares values, so treat any non-ISO result as
    # "not the expected date" and let the trigger cases fail on the old release.
    return a == b
