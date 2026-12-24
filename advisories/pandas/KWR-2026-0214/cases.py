"""Right-closed B/C resampling must not push bin right edges forward by a day."""
from datetime import datetime, timedelta
import math


def cases():
    return [
        ("B, closed right, midnight start", True,
         {"start": "2020-01-31 00:00:00", "periods": 80, "freq_hours": 1,
          "rule": "B", "closed": "right", "origin": "start_day", "label": "left"}),
        ("B, closed right, non-midnight start", True,
         {"start": "2020-01-31 09:00:00", "periods": 80, "freq_hours": 1,
          "rule": "B", "closed": "right", "origin": "start_day", "label": "left"}),
        ("C, closed right, label right", True,
         {"start": "2020-01-31 00:00:00", "periods": 80, "freq_hours": 1,
          "rule": "C", "closed": "right", "origin": "start_day", "label": "right"}),
        ("B, implicit closed right via origin=end", True,
         {"start": "2020-01-31 00:00:00", "periods": 80, "freq_hours": 1,
          "rule": "B", "closed": None, "origin": "end", "label": None}),
        ("B, closed left", False,
         {"start": "2020-01-31 00:00:00", "periods": 80, "freq_hours": 1,
          "rule": "B", "closed": "left", "origin": "start_day", "label": "left"}),
        ("D, closed right", False,
         {"start": "2020-01-31 00:00:00", "periods": 80, "freq_hours": 1,
          "rule": "D", "closed": "right", "origin": "start_day", "label": "left"}),
        ("B, closed right, midnight-only daily stamps", False,
         {"start": "2020-01-31 00:00:00", "periods": 10, "freq_hours": 24,
          "rule": "B", "closed": "right", "origin": "start_day", "label": "left"}),
    ]


def _prev_bday(d, is_business):
    d -= timedelta(days=1)
    if is_business:
        while d.weekday() >= 5:
            d -= timedelta(days=1)
    return d


def _next_bday(d, is_business):
    d += timedelta(days=1)
    if is_business:
        while d.weekday() >= 5:
            d += timedelta(days=1)
    return d


def expected(p):
    start = datetime.strptime(p["start"], "%Y-%m-%d %H:%M:%S")
    step = timedelta(hours=p["freq_hours"])
    stamps = [start + i * step for i in range(p["periods"])]

    is_business = p["rule"] in ("B", "C")
    origin = p["origin"]
    closed = p["closed"]
    if closed is None:
        closed = "right" if origin in ("end", "end_day") else "left"
    label = p["label"]
    if label is None:
        label = "right" if origin in ("end", "end_day") else "left"

    counts = {}
    if not is_business and origin in ("end", "start"):
        anchor = stamps[-1] if origin == "end" else stamps[0]
        one_day = timedelta(days=1)
        for t in stamps:
            diff = (t - anchor).total_seconds() / 86400.0
            if closed == "right":
                k = math.ceil(diff)
                right_edge = anchor + timedelta(days=k)
                left_edge = right_edge - one_day
            else:
                k = math.floor(diff)
                left_edge = anchor + timedelta(days=k)
                right_edge = left_edge + one_day
            bin_label = left_edge if label == "left" else right_edge
            key = bin_label.strftime("%Y-%m-%d")
            counts[key] = counts.get(key, 0) + 1
        return sorted(counts.items())

    for t in stamps:
        day = t.replace(hour=0, minute=0, second=0, microsecond=0)
        is_midnight = (t == day)
        if closed == "right":
            if is_midnight and (not is_business or day.weekday() < 5):
                right_edge = day
                left_edge = _prev_bday(day, is_business)
            else:
                if is_business and day.weekday() >= 5:
                    left_edge = _prev_bday(day, True)
                    right_edge = _next_bday(day, True)
                else:
                    left_edge = day
                    right_edge = _next_bday(day, is_business)
        else:
            if is_business and day.weekday() >= 5:
                left_edge = _prev_bday(day, True)
                right_edge = _next_bday(day, True)
            else:
                left_edge = day
                right_edge = _next_bday(day, is_business)

        bin_label = left_edge if label == "left" else right_edge
        key = bin_label.strftime("%Y-%m-%d")
        counts[key] = counts.get(key, 0) + 1

    return sorted(counts.items())


def observed(p):
    import pandas as pd

    idx = pd.date_range(start=p["start"], periods=p["periods"], freq=f"{p['freq_hours']}h")
    s = pd.Series(1, index=idx)
    kw = {"origin": p["origin"]}
    if p["closed"] is not None:
        kw["closed"] = p["closed"]
    if p["label"] is not None:
        kw["label"] = p["label"]
    res = s.resample(p["rule"], **kw).sum()
    return sorted((k.strftime("%Y-%m-%d"), int(v)) for k, v in res.items() if v > 0)
