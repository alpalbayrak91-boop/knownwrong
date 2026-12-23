"""Non-monotonic timezone conversions retain SORTED_ASC, disabling real sorts."""
from datetime import datetime, timedelta


EPOCH = datetime(1970, 1, 1)
CASEY = {
    "tz": "Antarctica/Casey",
    "offset": 660,
    "change": "2010-03-04T15:00:00",
    "new_offset": 480,
}
MAGADAN = {
    "tz": "Asia/Magadan",
    "offset": 720,
    "change": "2014-10-25T14:00:00",
    "new_offset": 600,
}
UTC = {"tz": "UTC", "offset": 0, "change": None, "new_offset": None}
NAIVE = {"tz": None, "offset": 0, "change": None, "new_offset": None}


def cases():
    return [
        ("Casey dates cross the backward local-date change", True,
         dict(CASEY, op="date", start="2010-03-04T13:00:00", n=4)),
        ("Casey regression with the first pre-change value omitted", True,
         dict(CASEY, op="date", start="2010-03-04T14:00:00", n=3)),
        ("Magadan hourly truncation enters repeated wall hours", True,
         dict(MAGADAN, op="truncate", start="2014-10-25T12:00:00", n=4)),
        ("Casey dates before the transition remain ordered", False,
         dict(CASEY, op="date", start="2010-03-04T11:00:00", n=3)),
        ("UTC dates cannot move backward", False,
         dict(UTC, op="date", start="2010-03-04T13:00:00", n=4)),
        ("Magadan truncation before the transition is monotone", False,
         dict(MAGADAN, op="truncate", start="2014-10-25T09:00:00", n=3)),
        ("Naive hourly truncation is monotone on the same fields", False,
         dict(NAIVE, op="truncate", start="2014-10-25T12:00:00", n=4)),
    ]


def observed(p):
    import polars as pl

    start = datetime.fromisoformat(p["start"])
    values = [start + timedelta(hours=i) for i in range(p["n"])]
    s = pl.Series("t", values, dtype=pl.Datetime("us"))
    if p["tz"] is None:
        s = s.sort()
    else:
        s = (s.dt.replace_time_zone("UTC").sort()
             .dt.convert_time_zone(p["tz"]))

    if p["op"] == "date":
        out = s.dt.date()
        return [out.min().isoformat()] + [
            value.isoformat() for value in out.sort().to_list()
        ]

    out = s.dt.truncate("1h")
    return [int(value) for value in out.sort().cast(pl.Int64).to_list()]


def offset_at(utc, p):
    if p["change"] is not None and utc >= datetime.fromisoformat(p["change"]):
        return p["new_offset"]
    return p["offset"]


def micros(value):
    delta = value - EPOCH
    return (delta.days * 86400 + delta.seconds) * 1000000 + delta.microseconds


def expected(p):
    # The payload offsets are tzdb facts, not stored answers: Casey changes
    # +11 -> +08 at 2010-03-04 15:00 UTC, and Magadan changes +12 -> +10 at
    # 2014-10-25 14:00 UTC. The issue states the aware-truncation rule:
    # "Truncation is performed on the local wall clock". Repeated wall times
    # resolve to the earliest valid UTC instant; sort must order those instants.
    start = datetime.fromisoformat(p["start"])
    utc_values = [start + timedelta(hours=i) for i in range(p["n"])]

    def local(utc):
        if p["tz"] is None:
            return utc
        return utc + timedelta(minutes=offset_at(utc, p))

    if p["op"] == "date":
        dates = [local(utc).date() for utc in utc_values]
        return [min(dates).isoformat()] + [
            value.isoformat() for value in sorted(dates)
        ]

    output_instants = []
    for utc in utc_values:
        bucket = local(utc).replace(minute=0, second=0, microsecond=0)
        if p["tz"] is None:
            value = bucket
        else:
            offsets = [p["offset"]]
            if p["change"] is not None:
                offsets.append(p["new_offset"])
            candidates = []
            for minutes in offsets:
                candidate = bucket - timedelta(minutes=minutes)
                if offset_at(candidate, p) == minutes:
                    candidates.append(candidate)
            value = min(candidates)
        output_instants.append(micros(value))

    return sorted(output_instants)
