"""DataFrame.to_json and Series.to_json mis-scale naive non-ns datetimes in epoch format."""
import json
from datetime import datetime


def cases():
    return [
        ("DataFrame index us, epoch ms", True,
         {"obj": "df", "where": "index", "ts": "2023-01-01T11:22:33.123456",
          "unit": "us", "tz": None, "orient": "columns", "date_format": "epoch", "date_unit": "ms"}),
        ("DataFrame column s, default date_format, orient records", True,
         {"obj": "df", "where": "col", "ts": "2023-01-01T11:22:33",
          "unit": "s", "tz": None, "orient": "records", "date_format": "epoch", "date_unit": "s"}),
        ("Series values ms, epoch us", True,
         {"obj": "series", "where": "col", "ts": "2021-06-15T08:00:00.250",
          "unit": "ms", "tz": None, "orient": "index", "date_format": "epoch", "date_unit": "us"}),
        ("DataFrame index ns is unaffected", False,
         {"obj": "df", "where": "index", "ts": "2023-01-01T11:22:33.123456",
          "unit": "ns", "tz": None, "orient": "columns", "date_format": "epoch", "date_unit": "ms"}),
        ("tz-aware UTC us index is unaffected", False,
         {"obj": "df", "where": "index", "ts": "2023-01-01T11:22:33.123456",
          "unit": "us", "tz": "UTC", "orient": "columns", "date_format": "epoch", "date_unit": "ms"}),
        ("iso date_format on us index is unaffected", False,
         {"obj": "df", "where": "index", "ts": "2023-01-01T11:22:33.123456",
          "unit": "us", "tz": None, "orient": "columns", "date_format": "iso", "date_unit": "ms"}),
    ]


def _make_dt(ts, unit, tz):
    import pandas as pd

    base = pd.DatetimeIndex([ts])
    values = base.values.astype("datetime64[%s]" % unit)
    idx = pd.Index(values)
    if tz is not None:
        idx = idx.tz_localize(tz)
    return idx


def observed(p):
    import pandas as pd

    dt = _make_dt(p["ts"], p["unit"], p.get("tz"))
    orient = p.get("orient", "columns")
    date_format = p.get("date_format", "epoch")
    date_unit = p.get("date_unit", "ms")
    if p.get("obj", "df") == "series":
        if p.get("where", "index") == "index":
            obj = pd.Series([12], index=dt)
        else:
            obj = pd.Series(dt)
    else:
        if p.get("where", "index") == "index":
            obj = pd.DataFrame({"v": [12]}, index=dt)
        else:
            obj = pd.DataFrame({"t": dt, "v": [12]})
    raw = obj.to_json(orient=orient, date_format=date_format, date_unit=date_unit)
    return json.loads(raw)


def _format_ts(ts, date_format, date_unit):
    if ts == "NaT":
        return None
    dt = datetime.fromisoformat(ts)
    if date_format == "iso":
        base = dt.strftime("%Y-%m-%dT%H:%M:%S")
        us = dt.microsecond
        if date_unit == "s":
            return base
        if date_unit == "ms":
            return f"{base}.{us // 1000:03d}"
        if date_unit == "us":
            return f"{base}.{us:06d}"
        return f"{base}.{us:06d}000"
    delta = dt - datetime(1970, 1, 1)
    total_us = (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
    if date_unit == "s":
        return total_us // 1_000_000
    if date_unit == "ms":
        return total_us // 1_000
    if date_unit == "us":
        return total_us
    return total_us * 1_000


def expected(p):
    orient = p.get("orient", "columns")
    date_format = p.get("date_format", "epoch")
    date_unit = p.get("date_unit", "ms")
    val = _format_ts(p["ts"], date_format, date_unit)
    if date_format == "iso" and val is not None and p.get("tz") == "UTC" and not (p.get("obj") == "series" and p.get("where") == "col"):
        val = val + "Z"
    key = "null" if val is None else str(val)
    if p.get("obj", "df") == "series":
        if p.get("where", "index") == "index":
            if orient == "index":
                return {key: 12}
            if orient == "split":
                return {"name": None, "index": [val], "data": [12]}
            return [12]
        else:
            if orient == "index":
                return {"0": val}
            if orient == "split":
                return {"name": None, "index": [0], "data": [val]}
            return [val]
    else:
        if p.get("where", "index") == "index":
            if orient == "columns":
                return {"v": {key: 12}}
            if orient == "index":
                return {key: {"v": 12}}
            if orient == "split":
                return {"columns": ["v"], "index": [val], "data": [[12]]}
            if orient == "records":
                return [{"v": 12}]
            return [[12]]
        else:
            if orient == "columns":
                return {"t": {"0": val}, "v": {"0": 12}}
            if orient == "index":
                return {"0": {"t": val, "v": 12}}
            if orient == "split":
                return {"columns": ["t", "v"], "index": [0], "data": [[val, 12]]}
            if orient == "records":
                return [{"t": val, "v": 12}]
            return [[val, 12]]
