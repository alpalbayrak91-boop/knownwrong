"""float32/Float32 year, month, day columns make to_datetime round YYYYMMDD to a neighboring day."""
from datetime import datetime, timezone


def cases():
    return [
        ("6-col float32, odd day 7, utc=True", True, {
            "as_dict": False, "utc": True, "has_time": True,
            "dtypes": {"year": "float32", "month": "float32", "day": "float32"},
            "rows": [[2024, 1, 7, 11, 42, 13]],
        }),
        ("3-col float32, odd day 19, utc=False", True, {
            "as_dict": False, "utc": False, "has_time": False,
            "dtypes": {"year": "float32", "month": "float32", "day": "float32"},
            "rows": [[2024, 9, 19]],
        }),
        ("3-col nullable Float32, dict input, year 1678", True, {
            "as_dict": True, "utc": False, "has_time": False,
            "dtypes": {"year": "Float32", "month": "Float32", "day": "Float32"},
            "rows": [[1678, 1, 7]],
        }),
        ("3-col float32, year 1677 (<= 2**24, exact)", False, {
            "as_dict": False, "utc": False, "has_time": False,
            "dtypes": {"year": "float32", "month": "float32", "day": "float32"},
            "rows": [[1677, 10, 7]],
        }),
        ("6-col float32, even day 24", False, {
            "as_dict": False, "utc": True, "has_time": True,
            "dtypes": {"year": "float32", "month": "float32", "day": "float32"},
            "rows": [[2024, 1, 24, 21, 59, 55]],
        }),
        ("3-col mixed float32 year with int32 month/day", False, {
            "as_dict": False, "utc": False, "has_time": False,
            "dtypes": {"year": "float32", "month": "int32", "day": "int32"},
            "rows": [[2024, 1, 7]],
        }),
        ("6-col float64, odd day 7", False, {
            "as_dict": False, "utc": True, "has_time": True,
            "dtypes": {"year": "float64", "month": "float64", "day": "float64"},
            "rows": [[2024, 1, 7, 11, 42, 13]],
        }),
    ]


def observed(p):
    import pandas as pd

    cols = ["year", "month", "day", "hour", "minute", "second"] if p["has_time"] else ["year", "month", "day"]
    dtypes = p["dtypes"]
    if p.get("as_dict", False):
        data = {}
        for i, col in enumerate(cols):
            dt = dtypes.get(col, dtypes["year"])
            data[col] = pd.Series([r[i] for r in p["rows"]], dtype=dt)
        arg = data
    else:
        frame = pd.DataFrame(p["rows"], columns=cols)
        for col in cols:
            frame[col] = frame[col].astype(dtypes.get(col, dtypes["year"]))
        arg = frame
    result = pd.to_datetime(arg, utc=p.get("utc", False))
    return [ts.isoformat() for ts in result]


def expected(p):
    # Integral calendar fields define the timestamp directly without float32 YYYYMMDD rounding.
    tz = timezone.utc if p.get("utc", False) else None
    result = []
    for row in p["rows"]:
        if p["has_time"]:
            y, m, d, hh, mm, ss = row
            ts = datetime(int(y), int(m), int(d), int(hh), int(mm), int(ss), tzinfo=tz)
        else:
            y, m, d = row
            ts = datetime(int(y), int(m), int(d), tzinfo=tz)
        result.append(ts.isoformat())
    return result
