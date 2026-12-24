"""pandas groupby.agg miscasts integer UDF results as timestamps on ArrowDtype timestamp columns."""
import datetime
from zoneinfo import ZoneInfo


def cases():
    vals = ["2012-01-01", "2012-01-02", "2013-01-01", "2013-01-02"]
    return [
        ("arrow ns UTC, SeriesGroupBy.agg year", True,
         {"unit": "ns", "tz": "UTC", "values": vals, "groups": [0, 0, 1, 1], "field": "year", "container": "series"}),
        ("arrow us naive, SeriesGroupBy.agg month", True,
         {"unit": "us", "tz": None, "values": ["2012-03-01", "2012-04-02", "2013-05-01", "2013-06-02"], "groups": [0, 0, 1, 1], "field": "month", "container": "series"}),
        ("arrow s America/New_York, DataFrameGroupBy.agg year", True,
         {"unit": "s", "tz": "America/New_York", "values": vals, "groups": [0, 0, 1, 1], "field": "year", "container": "frame"}),
        ("arrow ms UTC, UDF returns len", True,
         {"unit": "ms", "tz": "UTC", "values": vals, "groups": [0, 0, 1, 1], "field": "len", "container": "series"}),
        ("arrow s naive, UDF returns hour", True,
         {"unit": "s", "tz": None, "values": ["2012-01-01 05:00:00", "2012-01-02 06:00:00", "2013-01-01 07:00:00", "2013-01-02 08:00:00"], "groups": [0, 0, 1, 1], "field": "hour", "container": "series"}),
        ("arrow ns UTC, UDF returns the timestamp itself", False,
         {"unit": "ns", "tz": "UTC", "values": vals, "groups": [0, 0, 1, 1], "field": "self", "container": "series"}),
        ("arrow ns UTC, UDF returns a string", False,
         {"unit": "ns", "tz": "UTC", "values": vals, "groups": [0, 0, 1, 1], "field": "iso", "container": "series"}),
        ("arrow ns UTC, UDF returns a float", False,
         {"unit": "ns", "tz": "UTC", "values": vals, "groups": [0, 0, 1, 1], "field": "float", "container": "series"}),
    ]


def _make_func(field):
    if field == "self":
        return lambda x: x.iloc[0]
    if field == "iso":
        return lambda x: x.iloc[0].isoformat()
    if field == "float":
        return lambda x: float(x.iloc[0].year)
    if field == "len":
        return lambda x: len(x)
    if field == "const":
        return lambda x: 42
    return lambda x: getattr(x.iloc[0], field)


def observed(p):
    import pyarrow as pa
    import pandas as pd

    unit = p["unit"]
    tz = p["tz"]
    pa_type = pa.timestamp(unit=unit, tz=tz)
    dtype = pd.ArrowDtype(pa_type)
    if tz is not None:
        s = pd.Series(pd.to_datetime(p["values"], utc=True).astype(dtype))
    else:
        dts = [datetime.datetime.fromisoformat(v) for v in p["values"]]
        arr = pa.array(dts, type=pa.timestamp("us")).cast(pa_type)
        s = pd.Series(arr, dtype=dtype)
    df = pd.DataFrame({"a": p["groups"], "b": s})
    func = _make_func(p["field"])
    if p.get("container", "series") == "frame":
        result = df.groupby("a").agg(func)["b"]
    else:
        result = df.groupby("a")["b"].agg(func)
    return [str(v) for v in result.tolist()]


def expected(p):
    field = p["field"]
    tz = p["tz"]
    by_group = {}
    for g, v in zip(p["groups"], p["values"]):
        dt = datetime.datetime.fromisoformat(v)
        if tz is not None:
            dt = dt.replace(tzinfo=datetime.timezone.utc).astimezone(ZoneInfo(tz))
        by_group.setdefault(g, []).append(dt)
    out = []
    for g in sorted(by_group):
        grp = by_group[g]
        ts = grp[0]
        if field == "self":
            out.append(ts.isoformat())
        elif field == "iso":
            out.append(ts.isoformat())
        elif field == "float":
            out.append(str(float(ts.year)))
        elif field == "len":
            out.append(str(len(grp)))
        elif field == "const":
            out.append("42")
        else:
            out.append(str(getattr(ts, field)))
    return out


def same(a, b):
    def norm(v):
        try:
            return datetime.datetime.fromisoformat(v.replace(" ", "T"))
        except ValueError:
            return v
    return [norm(x) for x in a] == [norm(x) for x in b]
