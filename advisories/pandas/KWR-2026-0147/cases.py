"""pandas DataFrame.min and DataFrame.max on datetime64 or timedelta64 cast the result to float64 when any output
position is NaT from an all-NaT row or column, silently rounding non-NaT values that exceed 53-bit precision."""
import datetime
import re


def cases():
    ts1 = "2024-04-16 09:20:00.123456789"
    ts2 = "2025-01-01 00:00:00.000000001"
    ts_whole = "2024-04-16 09:20:00"
    td1 = "10000 days 06:05:01.123456789"
    td_small = "0 days 00:00:01.000000001"
    return [
        ("dt64[ns] max axis=1, one column, NaT + ns timestamp", True,
         {"op": "max", "axis": 1, "skipna": True, "dtype": "datetime64[ns]",
          "rows": [["NaT"], [ts1]]}),
        ("dt64[ns] min axis=1, two columns, all-NaT row + ns timestamp", True,
         {"op": "min", "axis": 1, "skipna": True, "dtype": "datetime64[ns]",
          "rows": [["NaT", "NaT"], [ts1, ts2]]}),
        ("dt64[ns] max axis=0, two columns, all-NaT col + ns timestamp", True,
         {"op": "max", "axis": 0, "skipna": True, "dtype": "datetime64[ns]",
          "rows": [["NaT", ts1], ["NaT", ts2]]}),
        ("td64[ns] max axis=1, one column, NaT + large timedelta", True,
         {"op": "max", "axis": 1, "skipna": True, "dtype": "timedelta64[ns]",
          "rows": [["NaT"], [td1]]}),
        ("dt64[ns] max axis=1, partial NaT row (no all-NaT row)", False,
         {"op": "max", "axis": 1, "skipna": True, "dtype": "datetime64[ns]",
          "rows": [["NaT", ts1], [ts1, ts2]]}),
        ("dt64[ns] max axis=1, one column, no NaT", False,
         {"op": "max", "axis": 1, "skipna": True, "dtype": "datetime64[ns]",
          "rows": [[ts1], [ts2]]}),
        ("dt64[ns] max axis=1, NaT + whole-second timestamp", False,
         {"op": "max", "axis": 1, "skipna": True, "dtype": "datetime64[ns]",
          "rows": [["NaT"], [ts_whole]]}),
        ("td64[ns] min axis=1, NaT + small timedelta", False,
         {"op": "min", "axis": 1, "skipna": True, "dtype": "timedelta64[ns]",
          "rows": [["NaT"], [td_small]]}),
    ]


def _unit(dtype):
    m = re.search(r"\[(ns|us|ms|s)\]$", dtype)
    return m.group(1) if m else "ns"


def _to_int(cell, dtype):
    u = _unit(dtype)
    scale = {"ns": 10 ** 9, "us": 10 ** 6, "ms": 10 ** 3, "s": 1}[u]
    digits = {"ns": 9, "us": 6, "ms": 3, "s": 0}[u]
    if dtype.startswith("datetime64"):
        date_part, _, frac = cell.partition(".")
        t = datetime.datetime.strptime(date_part, "%Y-%m-%d %H:%M:%S")
        seconds = int((t - datetime.datetime(1970, 1, 1)).total_seconds())
        fval = int(frac.ljust(digits, "0")[:digits]) if digits else 0
        return seconds * scale + fval
    if isinstance(cell, int):
        return cell
    m = re.match(r"^(-?\d+) days (\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?$", cell)
    days, hh, mm, ss, frac = m.groups()
    fval = int((frac or "").ljust(digits, "0")[:digits]) if digits else 0
    total_sec = int(days) * 86400 + int(hh) * 3600 + int(mm) * 60 + int(ss)
    return total_sec * scale + fval


def expected(p):
    rows = p["rows"]
    dtype = p["dtype"]
    op = p["op"]
    axis = p["axis"]
    skipna = p["skipna"]
    slices = rows if axis == 1 else [[r[j] for r in rows] for j in range(len(rows[0]))]
    out = []
    for sl in slices:
        if not skipna and any(c == "NaT" for c in sl):
            out.append(None)
            continue
        vals = [_to_int(c, dtype) for c in sl if c != "NaT"]
        if not vals:
            out.append(None)
        else:
            out.append(max(vals) if op == "max" else min(vals))
    return out


def observed(p):
    import numpy as np
    import pandas as pd

    dtype = p["dtype"]
    u = _unit(dtype)
    if dtype.startswith("timedelta64"):
        arr = np.array(
            [[np.timedelta64("NaT", u) if c == "NaT" else np.timedelta64(_to_int(c, dtype), u) for c in r] for r in p["rows"]],
            dtype=dtype,
        )
    else:
        arr = np.array(
            [[np.datetime64("NaT", u) if c == "NaT" else np.datetime64(_to_int(c, dtype), u) for c in r] for r in p["rows"]],
            dtype=dtype,
        )
    df = pd.DataFrame(arr)
    s = getattr(df, p["op"])(axis=p["axis"], skipna=p["skipna"])
    return [None if pd.isna(v) else int(v.asm8.view("i8")) for v in s]
