"""Condition and workaround for KWR-2026-0081."""


def sample(rng):
    n = rng.choice([2, 3, 4, 5])
    values = [None if rng.random() < 0.35 else float(rng.randint(1, 10)) for _ in range(n)]
    window = rng.choice([1, 2, 3])
    min_periods = rng.choice([None, None, window, 1])
    first_op = rng.choice(["count", "count", "sem", None])
    second_op = rng.choice(["sum", "mean", "min", "max", "median", "std", "var"])
    container = rng.choice(["series", "df", "groupby"])
    center = rng.choice([False, False, True])
    return {
        "values": values,
        "window": window,
        "min_periods": min_periods,
        "first_op": first_op,
        "second_op": second_op,
        "container": container,
        "center": center,
    }


def applies(p):
    if p["min_periods"] is not None:
        return False
    if p["first_op"] not in ("count", "sem"):
        return False
    vals = p["values"]
    n = len(vals)
    w = p["window"]
    center = p["center"]
    op = p["second_op"]
    for i in range(n):
        if center:
            offset = w // 2
            lo = max(0, i - offset)
            hi = min(n, i - offset + w)
        else:
            lo = max(0, i - w + 1)
            hi = i + 1
        present = [v for v in vals[lo:hi] if v is not None]
        if len(present) < w:
            if op == "sum":
                return True
            if op in ("std", "var"):
                if len(present) >= 2:
                    return True
            elif len(present) >= 1:
                return True
    return False


def workaround(p):
    import pandas as pd

    mp = p["window"] if p["min_periods"] is None else p["min_periods"]
    if p["container"] == "groupby":
        df = pd.DataFrame({"g": ["x"] * len(p["values"]), "a": p["values"]})
        r = df.groupby("g")["a"].rolling(window=p["window"], min_periods=mp, center=p["center"])
    elif p["container"] == "df":
        df = pd.DataFrame({"a": p["values"]}, dtype="float64")
        r = df.rolling(window=p["window"], min_periods=mp, center=p["center"])
    else:
        s = pd.Series(p["values"], dtype="float64")
        r = s.rolling(window=p["window"], min_periods=mp, center=p["center"])

    if p["first_op"] is not None:
        getattr(r, p["first_op"])()
    out = getattr(r, p["second_op"])()
    if p["container"] == "df":
        out = out["a"]
    return [None if pd.isna(v) else round(float(v), 6) for v in out.tolist()]
