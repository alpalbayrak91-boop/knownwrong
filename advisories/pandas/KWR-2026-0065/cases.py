"""pandas DataFrame.min(axis=1, skipna=False) and max(axis=1, skipna=False) ignore NaT values that precede valid
timestamps in timezone-aware datetime rows."""
import datetime


def cases():
    return [
        ("UTC min, leading NaT", True,
         {"op": "min", "rows": [["NaT", "1900-01-02"], ["1900-01-01", "1900-01-03"]], "tz": "UTC", "skipna": False}),
        ("UTC max, leading NaT", True,
         {"op": "max", "rows": [["NaT", "1900-01-02"], ["1900-01-01", "1900-01-03"]], "tz": "UTC", "skipna": False}),
        ("UTC min, middle NaT, three columns", True,
         {"op": "min", "rows": [["1900-01-01", "NaT", "1900-01-05"], ["1900-01-01", "1900-01-03", "1900-01-04"]],
          "tz": "UTC", "skipna": False}),
        ("US/Eastern min, leading NaT", True,
         {"op": "min", "rows": [["NaT", "2020-01-02"], ["2020-01-01", "2020-01-03"]], "tz": "US/Eastern", "skipna": False}),
        ("UTC min, NaT in last column only", False,
         {"op": "min", "rows": [["1900-01-02", "NaT"], ["1900-01-01", "1900-01-03"]], "tz": "UTC", "skipna": False}),
        ("naive datetimes, min, leading NaT", False,
         {"op": "min", "rows": [["NaT", "1900-01-02"], ["1900-01-01", "1900-01-03"]], "tz": None, "skipna": False}),
        ("UTC min, no NaT at all", False,
         {"op": "min", "rows": [["1900-01-02", "1900-01-05"], ["1900-01-01", "1900-01-03"]], "tz": "UTC", "skipna": False}),
        ("UTC max, all-NaT row", False,
         {"op": "max", "rows": [["NaT", "NaT"], ["1900-01-01", "1900-01-03"]], "tz": "UTC", "skipna": False}),
    ]


def _parse(s):
    if s == "NaT":
        return None
    return datetime.datetime.strptime(s, "%Y-%m-%d")


_OFFSETS = {
    "UTC": "+00:00",
    "US/Eastern": "-05:00",
    "Europe/Berlin": "+01:00",
    "Asia/Tokyo": "+09:00",
}


def observed(p):
    import pandas as pd
    rows = [[_parse(v) for v in r] for r in p["rows"]]
    df = pd.DataFrame(rows, columns=["c%d" % (i + 1) for i in range(len(rows[0]))])
    for c in df.columns:
        s = pd.to_datetime(df[c])
        df[c] = s.dt.tz_localize(p["tz"]) if p["tz"] is not None else s
    res = getattr(df, p["op"])(axis=1, skipna=p["skipna"])
    return [("NaT" if pd.isna(v) else v.isoformat()) for v in res]


def expected(p):
    rows = [[_parse(v) for v in r] for r in p["rows"]]
    suffix = _OFFSETS[p["tz"]] if p["tz"] is not None else ""
    out = []
    for row in rows:
        vals = [v for v in row if v is not None]
        if not p["skipna"] and len(vals) != len(row):
            out.append("NaT")
        elif not vals:
            out.append("NaT")
        else:
            m = min(vals) if p["op"] == "min" else max(vals)
            out.append(m.isoformat() + suffix)
    return out
