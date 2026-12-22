"""pandas groupby.agg miscasts integer UDF results as timestamps on an ArrowDtype timestamp column."""
import datetime


def cases():
    return [
        ("arrow ns UTC, year", True, {"unit": "ns", "tz": "UTC", "values": ["2012-01-01", "2012-01-02", "2013-01-01", "2013-01-02"], "groups": [0, 0, 1, 1], "field": "year"}),
        ("arrow us UTC, month", True, {"unit": "us", "tz": "UTC", "values": ["2012-03-01", "2012-04-02", "2013-05-01", "2013-06-02"], "groups": [0, 0, 1, 1], "field": "month"}),
        ("arrow s UTC, day", True, {"unit": "s", "tz": "UTC", "values": ["2012-01-05", "2012-01-06", "2013-02-07", "2013-02-08"], "groups": [0, 0, 1, 1], "field": "day"}),
        ("arrow ns UTC, UDF returns the timestamp itself", False, {"unit": "ns", "tz": "UTC", "values": ["2012-01-01", "2012-01-02", "2013-01-01", "2013-01-02"], "groups": [0, 0, 1, 1], "field": "self"}),
        ("arrow ns UTC, UDF returns a string", False, {"unit": "ns", "tz": "UTC", "values": ["2012-01-01", "2012-01-02", "2013-01-01", "2013-01-02"], "groups": [0, 0, 1, 1], "field": "iso"}),
        ("arrow ns UTC, UDF returns a float", False, {"unit": "ns", "tz": "UTC", "values": ["2012-01-01", "2012-01-02", "2013-01-01", "2013-01-02"], "groups": [0, 0, 1, 1], "field": "float"}),
    ]


def observed(p):
    import pyarrow as pa
    import pandas as pd

    dtype = pd.ArrowDtype(pa.timestamp(unit=p["unit"], tz=p["tz"]))
    dti = pd.to_datetime(p["values"], utc=True).astype(dtype)
    df = pd.DataFrame({"a": p["groups"], "b": dti})
    field = p["field"]
    if field == "self":
        func = lambda x: x.iloc[0]
    elif field == "iso":
        func = lambda x: x.iloc[0].isoformat()
    elif field == "float":
        func = lambda x: float(x.iloc[0].year)
    else:
        func = lambda x: getattr(x.iloc[0], field)
    result = df.groupby("a")["b"].agg(func)
    return [str(v) for v in result.tolist()]


def expected(p):
    # The aggregation function is applied to each group and its return value is the
    # group's result; pandas' documented agg contract is "the function's return value
    # for each group". So the correct result is simply the UDF applied to the first
    # element of each group, computed here with the standard library only.
    field = p["field"]
    firsts = {}
    for g, v in zip(p["groups"], p["values"]):
        if g not in firsts:
            firsts[g] = datetime.datetime.fromisoformat(v).replace(tzinfo=datetime.timezone.utc)
    out = []
    for g in sorted(firsts):
        ts = firsts[g]
        if field == "self":
            out.append(ts.isoformat())
        elif field == "iso":
            out.append(ts.isoformat())
        elif field == "float":
            out.append(str(float(ts.year)))
        else:
            out.append(str(getattr(ts, field)))
    return out


def same(a, b):
    # Timestamps are compared as instants, not as strings: pandas renders a
    # Timestamp as "2012-01-01 00:00:00+00:00" while isoformat() uses a "T".
    def norm(v):
        try:
            return datetime.datetime.fromisoformat(v.replace(" ", "T"))
        except ValueError:
            return v
    return [norm(x) for x in a] == [norm(x) for x in b]
