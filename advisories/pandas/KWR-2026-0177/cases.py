"""Centered time-based rolling truncates the first window when it extends past the last row."""
import datetime


def _payload(seconds, closed, agg):
    return {
        "times": [
            "2013-01-01 09:00:00",
            "2013-01-01 09:00:20",
            "2013-01-01 09:00:40",
        ],
        "values": [1, 2, 4],
        "seconds": seconds,
        "closed": closed,
        "agg": agg,
    }


def cases():
    return [
        # 90 seconds gives a 45-second half-width: the first window ends at
        # 09:00:45, beyond the last row at 09:00:40, and includes every row.
        ("sum, closed=right, first window ends past last row", True,
         _payload(90, "right", "sum")),
        ("sum, closed=both, first window ends past last row", True,
         _payload(90, "both", "sum")),
        ("sum, closed=left, first window ends past last row", True,
         _payload(90, "left", "sum")),
        ("count, closed=neither, first window ends past last row", True,
         _payload(90, "neither", "count")),
        # With 60 seconds, the first window ends at 09:00:30, before the last
        # row. Its windows are nontrivial but do not trigger the bad bound.
        ("sum, closed=right, first window ends before last row", False,
         _payload(60, "right", "sum")),
        ("sum, closed=both, first window ends before last row", False,
         _payload(60, "both", "sum")),
        ("sum, closed=left, first window ends before last row", False,
         _payload(60, "left", "sum")),
        ("count, closed=neither, first window ends before last row", False,
         _payload(60, "neither", "count")),
    ]


def expected(p):
    # A centered window of width W around timestamp t covers
    # [t-W/2, t+W/2], with endpoints opened according to `closed`:
    # right=(lower, upper], left=[lower, upper), both=[lower, upper],
    # neither=(lower, upper). No timestamp lies on an endpoint in these cases.
    times = [datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
             for s in p["times"]]
    half = datetime.timedelta(seconds=p["seconds"]) / 2
    closed = p["closed"]
    out = []
    for t in times:
        lo, hi = t - half, t + half
        members = []
        for s, value in zip(times, p["values"]):
            ok_lo = s >= lo if closed in ("left", "both") else s > lo
            ok_hi = s <= hi if closed in ("right", "both") else s < hi
            if ok_lo and ok_hi:
                members.append(value)
        if not members:
            out.append(float("nan"))  # offset windows default to min_periods=1
        elif p["agg"] == "sum":
            out.append(float(sum(members)))
        else:
            out.append(float(len(members)))
    return out


def observed(p):
    import pandas as pd
    df = pd.DataFrame({"x": p["values"]}, index=pd.to_datetime(p["times"]))
    rolling = df.rolling(
        str(p["seconds"]) + "s", closed=p["closed"], center=True
    ).x
    result = rolling.sum() if p["agg"] == "sum" else rolling.count()
    return [float(value) for value in result.tolist()]
