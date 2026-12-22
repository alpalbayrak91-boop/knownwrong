"""pandas DatetimeIndex.max()/min() on non-nanosecond units can return near-1970 timestamps."""


def cases():
    return [
        ("max, seconds unit, unsorted", True,
         {"values": ["2015-09-22 08:31:00", "2015-09-19 09:02:00", "2015-09-19 14:14:00"],
          "unit": "s", "op": "max"}),
        ("min, seconds unit, unsorted", True,
         {"values": ["2015-09-22 08:31:00", "2015-09-19 09:02:00", "2015-09-19 14:14:00"],
          "unit": "s", "op": "min"}),
        ("max, milliseconds unit, unsorted", True,
         {"values": ["2020-01-01 00:00:00", "2021-06-15 12:30:00", "2019-03-03 03:03:00"],
          "unit": "ms", "op": "max"}),
        ("min, microseconds unit, unsorted", True,
         {"values": ["2020-01-01 00:00:00", "2021-06-15 12:30:00", "2019-03-03 03:03:00"],
          "unit": "us", "op": "min"}),
        ("max, nanoseconds unit is unaffected", False,
         {"values": ["2015-09-22 08:31:00", "2015-09-19 09:02:00", "2015-09-19 14:14:00"],
          "unit": "ns", "op": "max"}),
        ("min, nanoseconds unit is unaffected", False,
         {"values": ["2020-01-01 00:00:00", "2021-06-15 12:30:00", "2019-03-03 03:03:00"],
          "unit": "ns", "op": "min"}),
        ("max, single element in seconds unit", False,
         {"values": ["2015-09-19 14:14:00"], "unit": "s", "op": "max"}),
        ("max, seconds unit, monotonically increasing", False,
         {"values": ["2015-09-19 09:02:00", "2015-09-19 14:14:00", "2015-09-22 08:31:00"],
          "unit": "s", "op": "max"}),
        ("min, milliseconds unit, monotonically increasing", False,
         {"values": ["2019-03-03 03:03:00", "2020-01-01 00:00:00", "2021-06-15 12:30:00"],
          "unit": "ms", "op": "min"}),
    ]


def observed(p):
    import pandas as pd
    # astype('datetime64[unit]') works on both 1.5.x and 3.x (as_unit does not exist in 1.5)
    idx = pd.DatetimeIndex(p["values"]).astype("datetime64[%s]" % p["unit"])
    return getattr(idx, p["op"])().isoformat()


def expected(p):
    # max()/min() of a DatetimeIndex is the largest/smallest timestamp it contains.
    # Timestamps are ISO strings with a fixed format, so lexicographic order is
    # chronological order; normalise to a common "YYYY-MM-DDTHH:MM:SS" form.
    stamps = [v.replace(" ", "T") for v in p["values"]]
    return (max(stamps) if p["op"] == "max" else min(stamps))
