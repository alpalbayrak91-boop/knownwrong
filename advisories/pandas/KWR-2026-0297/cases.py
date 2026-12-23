"""DatetimeIndex.intersection invents dates for disjoint stepped slices sharing a freq (GH#42104)."""


def cases():
    return [
        ("quarterly, even vs odd slices", True,
         {"dates": ["2018-12-31", "2019-03-31", "2019-06-30", "2019-09-30",
                    "2019-12-31", "2020-03-31"], "freq": "quarter", "step": 2}),
        ("monthly, even vs odd slices", True,
         {"dates": ["2020-01-31", "2020-02-29", "2020-03-31", "2020-04-30",
                    "2020-05-31", "2020-06-30"], "freq": "month", "step": 2}),
        ("yearly, even vs odd slices", True,
         {"dates": ["2015-12-31", "2016-12-31", "2017-12-31", "2018-12-31",
                    "2019-12-31", "2020-12-31"], "freq": "year", "step": 2}),
        ("quarterly, overlapping slices", False,
         {"dates": ["2018-12-31", "2019-03-31", "2019-06-30", "2019-09-30",
                    "2019-12-31", "2020-03-31"], "freq": "quarter", "step": 1}),
        ("monthly, freq dropped before intersecting", False,
         {"dates": ["2020-01-31", "2020-02-29", "2020-03-31", "2020-04-30",
                    "2020-05-31", "2020-06-30"], "freq": None, "step": 2}),
        ("daily, overlapping slices", False,
         {"dates": ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04",
                    "2020-01-05", "2020-01-06"], "freq": "day", "step": 1}),
    ]


def observed(p):
    import pandas as pd

    # Offset objects avoid frequency aliases whose spellings changed between releases.
    freqs = {
        "quarter": pd.offsets.QuarterEnd(startingMonth=12),
        "month": pd.offsets.MonthEnd(),
        "year": pd.offsets.YearEnd(month=12),
        "day": pd.offsets.Day(),
    }
    freq = None if p["freq"] is None else freqs[p["freq"]]
    idx = pd.DatetimeIndex(p["dates"], freq=freq)
    left = idx[::p["step"]]
    right = idx[1::p["step"]]
    return [d.strftime("%Y-%m-%d") for d in left.intersection(right)]


def expected(p):
    # Set intersection is defined purely by membership: return the sorted dates present
    # in both operands. Frequency metadata must not change which dates are returned.
    dates = p["dates"]
    left = set(dates[::p["step"]])
    right = set(dates[1::p["step"]])
    return sorted(left & right)
