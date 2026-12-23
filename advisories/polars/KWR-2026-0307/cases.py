"""Tz-aware dt.date() retains SORTED_ASC across Casey's backward local-date change."""
from datetime import datetime, timedelta


CASEY = {
    "tz": "Antarctica/Casey",
    "offset": 660,
    "change": "2010-03-04T15:00:00",
    "new_offset": 480,
}
UTC = {"tz": "UTC", "offset": 0, "change": None, "new_offset": None}


def cases():
    return [
        ("Casey dates cross the backward local-date change", True,
         dict(CASEY, start="2010-03-04T13:00:00", n=4)),
        ("Casey regression with the first pre-change value omitted", True,
         dict(CASEY, start="2010-03-04T14:00:00", n=3)),
        ("Casey regression with an earlier minimum still breaks sort", True,
         dict(CASEY, start="2010-03-04T12:00:00", n=4)),
        ("Casey dates before the transition remain ordered", False,
         dict(CASEY, start="2010-03-04T11:00:00", n=3)),
        ("UTC dates at the same instants cannot move backward", False,
         dict(UTC, start="2010-03-04T13:00:00", n=4)),
        ("Casey dates after the transition remain ordered", False,
         dict(CASEY, start="2010-03-04T15:00:00", n=3)),
    ]


def observed(p):
    import polars as pl

    start = datetime.fromisoformat(p["start"])
    values = [start + timedelta(hours=i) for i in range(p["n"])]
    s = pl.Series("t", values, dtype=pl.Datetime("us"))
    s = (s.dt.replace_time_zone("UTC").sort()
         .dt.convert_time_zone(p["tz"]))
    out = s.dt.date()
    return [out.min().isoformat()] + [
        value.isoformat() for value in out.sort().to_list()
    ]


def offset_at(utc, p):
    if p["change"] is not None and utc >= datetime.fromisoformat(p["change"]):
        return p["new_offset"]
    return p["offset"]


def expected(p):
    # Tzdb fact: Casey changes from +11 to +08 at 2010-03-04 15:00 UTC.
    # dt.date() extracts each instant's local calendar date; min() and sort()
    # must respectively find and order the minimum of those extracted dates.
    start = datetime.fromisoformat(p["start"])
    utc_values = [start + timedelta(hours=i) for i in range(p["n"])]
    dates = [
        (utc + timedelta(minutes=offset_at(utc, p))).date()
        for utc in utc_values
    ]
    return [min(dates).isoformat()] + [
        value.isoformat() for value in sorted(dates)
    ]
