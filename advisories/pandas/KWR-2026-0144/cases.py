"""rolling() with a time window on s/ms/us datetime or timedelta indexes inflates the window."""


def cases():
    return [
        ("us DatetimeIndex, 2s window", True,
         {"unit": "us", "kind": "datetime", "offsets": [0, 2, 3, 6, 7],
          "values": [1, 2, 3, 4, 5], "window": "2s", "closed": "right"}),
        ("ms DatetimeIndex, 1s window", True,
         {"unit": "ms", "kind": "datetime", "offsets": [0, 1, 2, 3],
          "values": [2, 3, 4, 5], "window": "1s", "closed": "right"}),
        ("s TimedeltaIndex, 2s window", True,
         {"unit": "s", "kind": "timedelta", "offsets": [0, 1, 2, 4, 5],
          "values": [1, 1, 2, 3, 4], "window": "2s", "closed": "right"}),
        ("s on= column, 2s window", True,
         {"unit": "s", "kind": "on_col", "offsets": [0, 2, 4, 6],
          "values": [1, 2, 3, 4], "window": "2s", "closed": "both"}),
        ("ns DatetimeIndex, 2s window", False,
         {"unit": "ns", "kind": "datetime", "offsets": [0, 2, 3, 6, 7],
          "values": [1, 2, 3, 4, 5], "window": "2s", "closed": "right"}),
        ("s unit with integer window", False,
         {"unit": "s", "kind": "datetime", "offsets": [0, 2, 3, 6, 7],
          "values": [1, 2, 3, 4, 5], "window": 2, "closed": "right"}),
        ("s unit with window wider than data span", False,
         {"unit": "s", "kind": "datetime", "offsets": [0, 1, 2],
          "values": [1, 2, 3], "window": "10s", "closed": "right"}),
    ]


def observed(p):
    import pandas as pd

    base = pd.Timestamp("2023-01-01 09:00:00")
    if p["kind"] == "timedelta":
        idx = pd.to_timedelta(p["offsets"], unit="s").as_unit(p["unit"])
        s = pd.Series(p["values"], index=idx, dtype="float64")
        res = s.rolling(p["window"], closed=p["closed"]).sum()
    elif p["kind"] == "on_col":
        idx = pd.DatetimeIndex([base + pd.Timedelta(seconds=t) for t in p["offsets"]]).as_unit(p["unit"])
        df = pd.DataFrame({"t": idx, "v": p["values"]})
        res = df.rolling(p["window"], on="t", closed=p["closed"]).sum()["v"]
    else:
        idx = pd.DatetimeIndex([base + pd.Timedelta(seconds=t) for t in p["offsets"]]).as_unit(p["unit"])
        s = pd.Series(p["values"], index=idx, dtype="float64")
        res = s.rolling(p["window"], closed=p["closed"]).sum()
    return [None if pd.isna(v) else float(v) for v in res.tolist()]


def expected(p):
    offsets = p["offsets"]
    values = p["values"]
    w = p["window"]
    closed = p["closed"]
    n = len(offsets)
    if isinstance(w, int):
        out = []
        for i in range(n):
            if i + 1 < w:
                out.append(None)
            else:
                out.append(float(sum(values[i - w + 1 : i + 1])))
        return out

    width = int(w.rstrip("s"))
    out = []
    for i, t in enumerate(offsets):
        lo = t - width
        acc = []
        for j in range(i + 1):
            tj = offsets[j]
            if closed == "right":
                ok = lo < tj <= t
            elif closed == "left":
                ok = lo <= tj < t
            elif closed == "both":
                ok = lo <= tj <= t
            else:
                ok = lo < tj < t
            if ok:
                acc.append(values[j])
        out.append(None if not acc else float(sum(acc)))
    return out
