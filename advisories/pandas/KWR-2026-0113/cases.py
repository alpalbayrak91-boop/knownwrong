"""Series and DatetimeIndex reductions on non-nanosecond datetime64 return near-1970 timestamps."""


def cases():
    return [
        ("DatetimeIndex.max, seconds, unsorted", True,
         {"container": "dti", "op": "max", "unit": "s", "skipna": True,
          "values": ["2015-09-22 08:31:00", "2015-09-19 09:02:00", "2015-09-19 14:14:00"]}),
        ("DatetimeIndex.max, seconds, sorted with NaT", True,
         {"container": "dti", "op": "max", "unit": "s", "skipna": True,
          "values": ["2015-09-19 09:02:00", "2015-09-22 08:31:00", None]}),
        ("Series.min, milliseconds, sorted", True,
         {"container": "series", "op": "min", "unit": "ms", "skipna": True,
          "values": ["2019-03-03 03:03:00", "2020-01-01 00:00:00", "2021-06-15 12:30:00"]}),
        ("Series.median, microseconds, unsorted", True,
         {"container": "series", "op": "median", "unit": "us", "skipna": True,
          "values": ["2020-01-01 00:00:00", "2021-06-15 12:30:00", "2019-03-03 03:03:00"]}),
        ("DatetimeIndex.max, nanoseconds is unaffected", False,
         {"container": "dti", "op": "max", "unit": "ns", "skipna": True,
          "values": ["2015-09-22 08:31:00", "2015-09-19 09:02:00", "2015-09-19 14:14:00"]}),
        ("DatetimeIndex.max, seconds, monotonically increasing no NaT", False,
         {"container": "dti", "op": "max", "unit": "s", "skipna": True,
          "values": ["2015-09-19 09:02:00", "2015-09-19 14:14:00", "2015-09-22 08:31:00"]}),
        ("Series.max, seconds, skipna=False with NaT returns NaT", False,
         {"container": "series", "op": "max", "unit": "s", "skipna": False,
          "values": ["2015-09-22 08:31:00", None, "2015-09-19 09:02:00"]}),
    ]


def observed(p):
    import pandas as pd

    idx = pd.DatetimeIndex(p["values"]).astype("datetime64[%s]" % p["unit"])
    obj = idx if p["container"] == "dti" else pd.Series(idx)
    res = getattr(obj, p["op"])(skipna=p["skipna"])
    return None if pd.isna(res) else res.isoformat()


def expected(p):
    vals = [v.replace(" ", "T") for v in p["values"] if v is not None]
    has_na = any(v is None for v in p["values"])
    if not vals or (not p["skipna"] and has_na):
        return None
    if p["op"] == "max":
        return max(vals)
    if p["op"] == "min":
        return min(vals)
    # median (odd count of non-null timestamps)
    s = sorted(vals)
    return s[len(s) // 2]
