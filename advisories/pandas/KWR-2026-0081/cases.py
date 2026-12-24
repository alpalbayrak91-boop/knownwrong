"""Rolling.count() or sem() with min_periods=None mutates self.min_periods to 0 (pandas 1.2.0-1.2.1)."""
import statistics


def cases():
    return [
        ("count then sum, min_periods=None", True,
         {"values": [None, 1.0, 2.0], "window": 2, "min_periods": None,
          "first_op": "count", "second_op": "sum", "container": "series", "center": False}),
        ("sem then sum (indirect via count), min_periods=None", True,
         {"values": [None, 1.0, 2.0, 3.0], "window": 2, "min_periods": None,
          "first_op": "sem", "second_op": "sum", "container": "series", "center": False}),
        ("count then mean on DataFrame, min_periods=None", True,
         {"values": [None, 1.0, 2.0], "window": 2, "min_periods": None,
          "first_op": "count", "second_op": "mean", "container": "df", "center": False}),
        ("count then sum on GroupBy rolling, min_periods=None", True,
         {"values": [None, 1.0, 2.0], "window": 2, "min_periods": None,
          "first_op": "count", "second_op": "sum", "container": "groupby", "center": False}),
        ("sum only without count/sem", False,
         {"values": [None, 1.0, 2.0], "window": 2, "min_periods": None,
          "first_op": None, "second_op": "sum", "container": "series", "center": False}),
        ("count then sum with explicit min_periods=2", False,
         {"values": [None, 1.0, 2.0], "window": 2, "min_periods": 2,
          "first_op": "count", "second_op": "sum", "container": "series", "center": False}),
        ("count then mean with window=1 and no partial window", False,
         {"values": [None, 1.0, 2.0], "window": 1, "min_periods": None,
          "first_op": "count", "second_op": "mean", "container": "series", "center": False}),
    ]


def observed(p):
    import pandas as pd

    if p["container"] == "groupby":
        df = pd.DataFrame({"g": ["x"] * len(p["values"]), "a": p["values"]})
        r = df.groupby("g")["a"].rolling(window=p["window"], min_periods=p["min_periods"], center=p["center"])
    elif p["container"] == "df":
        df = pd.DataFrame({"a": p["values"]}, dtype="float64")
        r = df.rolling(window=p["window"], min_periods=p["min_periods"], center=p["center"])
    else:
        s = pd.Series(p["values"], dtype="float64")
        r = s.rolling(window=p["window"], min_periods=p["min_periods"], center=p["center"])

    if p["first_op"] is not None:
        getattr(r, p["first_op"])()
    out = getattr(r, p["second_op"])()
    if p["container"] == "df":
        out = out["a"]
    return [None if pd.isna(v) else round(float(v), 6) for v in out.tolist()]


def expected(p):
    vals = p["values"]
    n = len(vals)
    w = p["window"]
    mp = w if p["min_periods"] is None else p["min_periods"]
    center = p["center"]
    op = p["second_op"]
    out = []
    for i in range(n):
        if center:
            offset = w // 2
            lo = max(0, i - offset)
            hi = min(n, i - offset + w)
        else:
            lo = max(0, i - w + 1)
            hi = i + 1
        present = [v for v in vals[lo:hi] if v is not None]
        if len(present) < mp:
            out.append(None)
        elif op == "sum":
            out.append(round(float(sum(present)), 6))
        elif op == "mean":
            out.append(round(float(sum(present)) / len(present), 6) if present else None)
        elif op == "min":
            out.append(round(float(min(present)), 6) if present else None)
        elif op == "max":
            out.append(round(float(max(present)), 6) if present else None)
        elif op == "median":
            out.append(round(float(statistics.median(present)), 6) if present else None)
        elif op == "std":
            out.append(round(float(statistics.stdev(present)), 6) if len(present) >= 2 else None)
        elif op == "var":
            out.append(round(float(statistics.variance(present)), 6) if len(present) >= 2 else None)
        else:
            raise ValueError(op)
    return out
