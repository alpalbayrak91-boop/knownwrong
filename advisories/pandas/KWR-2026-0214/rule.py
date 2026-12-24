from datetime import datetime, timedelta
import random


def sample(rng: random.Random):
    rule = rng.choice(["B", "B", "C", "D"])
    origin = rng.choice(["start_day", "start_day", "start", "epoch", "end", "end_day"])
    closed = rng.choice(["right", "left", None])
    label = rng.choice(["left", "right", None])
    start_day = rng.choice([
        "2020-01-31", "2020-02-01", "2020-02-03", "2020-02-04", "2020-02-07"
    ])
    start_hour = rng.choice([0, 0, 6, 9, 15])
    freq_hours = rng.choice([1, 4, 12, 24])
    periods = rng.randint(4, 30) if freq_hours < 24 else rng.randint(3, 8)
    return {
        "start": f"{start_day} {start_hour:02d}:00:00",
        "periods": periods,
        "freq_hours": freq_hours,
        "rule": rule,
        "closed": closed,
        "origin": origin,
        "label": label,
    }


def applies(p):
    if p["rule"] not in ("B", "C"):
        return False
    closed = p["closed"]
    if closed is None:
        closed = "right" if p["origin"] in ("end", "end_day") else "left"
    if closed != "right":
        return False
    start = datetime.strptime(p["start"], "%Y-%m-%d %H:%M:%S")
    step = timedelta(hours=p["freq_hours"])
    for i in range(p["periods"]):
        t = start + i * step
        if t.weekday() < 5 and (t.hour or t.minute or t.second):
            return True
    return False


def workaround(p):
    import pandas as pd

    idx = pd.date_range(start=p["start"], periods=p["periods"], freq=f"{p['freq_hours']}h")
    s = pd.Series(1, index=idx)
    origin = p["origin"]
    closed = p["closed"]
    if closed is None:
        closed = "right" if origin in ("end", "end_day") else "left"
    label = p["label"]
    if label is None:
        label = "right" if origin in ("end", "end_day") else "left"
    if closed == "right":
        shifted = s.set_axis(s.index - pd.Timedelta(1, unit="ns"))
        res = shifted.resample(p["rule"], closed="left", label=label, origin="start_day").sum()
    else:
        res = s.resample(p["rule"], closed="left", label=label, origin="start_day").sum()
    return sorted((k.strftime("%Y-%m-%d"), int(v)) for k, v in res.items() if v > 0)
