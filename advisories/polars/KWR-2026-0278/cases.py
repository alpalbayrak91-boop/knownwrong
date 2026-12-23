"""Stale sorted flags in polars corrupt aggregates after temporal operations introduce nulls."""
from datetime import date, datetime, timedelta, timezone


def _gap_series():
    # Half-hourly wall times across the 2021-03-14 America/New_York DST gap.
    return [
        (datetime(2021, 3, 14, 1) + timedelta(minutes=30 * i)).isoformat()
        for i in range(8)
    ]


def _summer_series():
    # The same shape on a date without a DST transition.
    return [
        (datetime(2021, 6, 14, 1) + timedelta(minutes=30 * i)).isoformat()
        for i in range(8)
    ]


def _overflow_dates():
    return [
        date(1, 1, 1).isoformat(),
        date(1969, 12, 31).isoformat(),
        date(2000, 5, 5).isoformat(),
        date(9999, 12, 31).isoformat(),
    ]


def _inrange_dates():
    return [
        date(1969, 12, 31).isoformat(),
        date(1970, 1, 1).isoformat(),
        date(2000, 5, 5).isoformat(),
        date(2100, 1, 1).isoformat(),
    ]


def cases():
    return [
        ("tz gap, max", True, {"kind": "tz", "values": _gap_series(), "op": "max"}),
        ("tz gap, group_by", True, {"kind": "tz", "values": _gap_series(), "op": "group"}),
        ("ns cast overflow, min", True, {"kind": "ns", "values": _overflow_dates(), "op": "min"}),
        ("ns cast overflow, max", True, {"kind": "ns", "values": _overflow_dates(), "op": "max"}),
        ("ns cast overflow, n_unique", True, {"kind": "ns", "values": _overflow_dates(), "op": "n_unique"}),
        ("ns cast overflow, group_by", True, {"kind": "ns", "values": _overflow_dates(), "op": "group"}),
        # Near misses: no nulls are introduced, so retaining the sorted flag is valid.
        ("tz no gap, max", False, {"kind": "tz", "values": _summer_series(), "op": "max"}),
        ("tz no gap, group_by", False, {"kind": "tz", "values": _summer_series(), "op": "group"}),
        ("ns cast in range, min", False, {"kind": "ns", "values": _inrange_dates(), "op": "min"}),
        ("ns cast in range, max", False, {"kind": "ns", "values": _inrange_dates(), "op": "max"}),
        ("ns cast in range, n_unique", False, {"kind": "ns", "values": _inrange_dates(), "op": "n_unique"}),
        ("ns cast in range, group_by", False, {"kind": "ns", "values": _inrange_dates(), "op": "group"}),
    ]


def _build(p):
    import polars as pl

    if p["kind"] == "tz":
        s = pl.Series("t", [datetime.fromisoformat(v) for v in p["values"]]).sort()
        return s.dt.replace_time_zone("America/New_York", non_existent="null")
    s = pl.Series("t", [date.fromisoformat(v) for v in p["values"]]).sort()
    return s.cast(pl.Datetime("ns"), strict=False)


def _iso(value):
    return None if value is None else value.isoformat()


def observed(p):
    import polars as pl

    s = _build(p)
    op = p["op"]
    if op == "max":
        return _iso(s.max())
    if op == "min":
        return _iso(s.min())
    if op == "n_unique":
        return int(s.n_unique())

    df = pl.DataFrame({"t": s}).group_by("t").len().sort("t")
    rows = [(_iso(value), int(count)) for value, count in df.rows()]
    # Canonicalize row order independently of the group_by implementation.
    return sorted(rows, key=lambda row: (row[0] is not None, row[0] or ""))


def expected(p):
    # Documented rules: non_existent="null" means "Return null" for a nonexistent
    # wall time; strict=False makes an overflowing cast produce null. min/max ignore
    # nulls, n_unique counts null as one distinct value, and group_by combines nulls.
    if p["kind"] == "tz":
        # New York jumped from 02:00 UTC-5 to 03:00 UTC-4 on 2021-03-14, making
        # 02:00 and 02:30 nonexistent. Every wall time on 2021-06-14 is UTC-4.
        spring_forward = p["values"][0].startswith("2021-03-14")
        vals = []
        for text in p["values"]:
            wall = datetime.fromisoformat(text)
            if spring_forward and wall.hour == 2:
                vals.append(None)
                continue
            offset_hours = (-5 if wall.hour < 2 else -4) if spring_forward else -4
            offset = timezone(timedelta(hours=offset_hours))
            vals.append(wall.replace(tzinfo=offset))
    else:
        # A Datetime("ns") value is signed 64-bit nanoseconds since the Unix epoch.
        # Compute each date's midnight exactly and null it if that integer overflows.
        epoch_ordinal = date(1970, 1, 1).toordinal()
        vals = []
        for text in p["values"]:
            d = date.fromisoformat(text)
            ns = (d.toordinal() - epoch_ordinal) * 86400 * 1000000000
            if -(1 << 63) <= ns <= (1 << 63) - 1:
                vals.append(datetime(d.year, d.month, d.day))
            else:
                vals.append(None)

    present = [value for value in vals if value is not None]
    op = p["op"]
    if op == "max":
        return max(present).isoformat()
    if op == "min":
        return min(present).isoformat()
    if op == "n_unique":
        return len(set(vals))

    counts = {}
    for value in vals:
        counts[value] = counts.get(value, 0) + 1
    ordered = sorted(
        counts,
        key=lambda value: (value is not None, "" if value is None else value.isoformat()),
    )
    return [(_iso(value), counts[value]) for value in ordered]
