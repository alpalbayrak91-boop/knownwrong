"""Centered time-based rolling truncates the first window when it extends past the last row."""
import datetime
import statistics


def _payload(seconds, closed, agg, container="df", center=True):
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
        "container": container,
        "center": center,
    }


def cases():
    return [
        ("sum, closed=right, first window ends past last row", True,
         _payload(90, "right", "sum")),
        ("mean, closed=both, Series, first window ends past last row", True,
         _payload(90, "both", "mean", container="series")),
        ("max, closed=left, first window ends past last row", True,
         _payload(90, "left", "max")),
        ("count, closed=neither, first window ends past last row", True,
         _payload(90, "neither", "count")),
        ("sum, closed=right, exact boundary == last row", False,
         _payload(80, "right", "sum")),
        ("sum, closed=both, first window ends before last row", False,
         _payload(60, "both", "sum")),
        ("sum, center=False, 90s", False,
         _payload(90, "right", "sum", center=False)),
        ("count, closed=neither, first window ends before last row", False,
         _payload(60, "neither", "count")),
    ]


def _agg_values(members, agg):
    if not members:
        return None
    if agg == "sum":
        return round(float(sum(members)), 6)
    if agg == "count":
        return float(len(members))
    if agg == "mean":
        return round(float(sum(members)) / len(members), 6)
    if agg == "min":
        return round(float(min(members)), 6)
    if agg == "max":
        return round(float(max(members)), 6)
    if agg == "median":
        return round(float(statistics.median(members)), 6)
    raise ValueError(agg)


def expected(p):
    times = [datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S") for s in p["times"]]
    win = datetime.timedelta(seconds=p["seconds"])
    half = win / 2
    closed = p["closed"]
    center = p.get("center", True)
    out = []
    for i, t in enumerate(times):
        if center:
            lo, hi = t - half, t + half
            members = []
            for s, value in zip(times, p["values"]):
                ok_lo = s >= lo if closed in ("left", "both") else s > lo
                ok_hi = s <= hi if closed in ("right", "both") else s < hi
                if ok_lo and ok_hi:
                    members.append(value)
        else:
            lo = t - win
            end_idx = i + 1 if closed in ("right", "both") else i
            members = []
            for j in range(end_idx):
                s = times[j]
                ok_lo = s >= lo if closed in ("left", "both") else s > lo
                if ok_lo:
                    members.append(p["values"][j])
        out.append(_agg_values(members, p["agg"]))
    return out


def observed(p):
    import pandas as pd

    idx = pd.to_datetime(p["times"])
    center = p.get("center", True)
    if p.get("container") == "series":
        obj = pd.Series(p["values"], index=idx)
        rolling = obj.rolling(f"{p['seconds']}s", closed=p["closed"], center=center)
    else:
        obj = pd.DataFrame({"x": p["values"]}, index=idx)
        rolling = obj.rolling(f"{p['seconds']}s", closed=p["closed"], center=center)["x"]
    result = getattr(rolling, p["agg"])()
    return [None if pd.isna(v) else round(float(v), 6) for v in result.tolist()]
