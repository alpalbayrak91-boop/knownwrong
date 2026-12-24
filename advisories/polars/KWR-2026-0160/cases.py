"""polars quantile() with a per-group expression evaluates q once on the whole frame for all groups."""

import math


def _quantile_py(vals, q, method):
    xs = sorted(v for v in vals if v is not None)
    if not xs:
        return None
    n = len(xs)
    if n == 1 or q == 0.0:
        return float(xs[0])
    if q == 1.0:
        return float(xs[-1])
    if method == "equiprobable":
        idx = max(0, min(n - 1, math.ceil(q * n) - 1))
        return float(xs[idx])
    pos = (n - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if method == "lower":
        return float(xs[lo])
    if method == "higher":
        return float(xs[math.ceil(pos)])
    if method == "nearest":
        return float(xs[int(math.floor(pos + 0.5))])
    if method == "midpoint":
        return float((xs[lo] + xs[hi]) / 2.0)
    if method == "linear":
        frac = pos - lo
        return float(xs[lo] + frac * (xs[hi] - xs[lo]))
    raise ValueError(method)


def _agg_q(qs, q_fn):
    vals = [v for v in qs if v is not None]
    if q_fn == "first":
        return float(vals[0])
    if q_fn == "last":
        return float(vals[-1])
    if q_fn == "min":
        return float(min(vals))
    if q_fn == "max":
        return float(max(vals))
    if q_fn == "mean":
        return float(sum(vals) / len(vals))
    if q_fn == "median":
        s = sorted(vals)
        m = len(s)
        return float(s[m // 2] if m % 2 else (s[m // 2 - 1] + s[m // 2]) / 2.0)
    raise ValueError(q_fn)


def cases():
    return [
        ("cross join nearest q.first()", True,
         {"g": [0, 0, 0, 1, 1, 1, 2, 2, 2], "x": [1, 2, 3, 1, 2, 3, 1, 2, 3],
          "q": [0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0],
          "q_fn": "first", "method": "nearest", "mode": "group_by", "dtype": "Int64"}),
        ("non-cross linear q.first()", True,
         {"g": [0, 0, 0, 1, 1, 1, 1, 2, 2], "x": [1, 2, 3, 10, 20, 30, 40, 100, 200],
          "q": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5],
          "q_fn": "first", "method": "linear", "mode": "group_by", "dtype": "Float64"}),
        ("window over() midpoint q.max()", True,
         {"g": [0, 0, 0, 1, 1, 1], "x": [1, 2, 3, 10, 20, 30],
          "q": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
          "q_fn": "max", "method": "midpoint", "mode": "over", "dtype": "Int64"}),
        ("lazy group_by equiprobable q.min()", True,
         {"g": [0, 0, 0, 1, 1, 1], "x": [1, 2, 3, 10, 20, 30],
          "q": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
          "q_fn": "min", "method": "equiprobable", "mode": "lazy_group_by", "dtype": "Float64"}),
        ("group_by_dynamic higher q.last()", True,
         {"g": [0, 0, 0, 1, 1, 1], "x": [1, 2, 3, 10, 20, 30],
          "q": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
          "q_fn": "last", "method": "higher", "mode": "dynamic", "dtype": "Int64"}),
        ("rolling lower q.mean()", True,
         {"g": [0, 0, 0, 1, 1, 1], "x": [1, 2, 3, 10, 20, 30],
          "q": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
          "q_fn": "mean", "method": "lower", "mode": "rolling", "dtype": "Int64"}),
        ("all groups same q", False,
         {"g": [0, 0, 0, 1, 1, 1], "x": [1, 2, 3, 10, 20, 30],
          "q": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
          "q_fn": "first", "method": "nearest", "mode": "group_by", "dtype": "Int64"}),
        ("scalar literal q", False,
         {"g": [0, 0, 0, 1, 1, 1], "x": [1, 2, 3, 10, 20, 30],
          "q": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
          "q_fn": "literal", "method": "linear", "mode": "group_by", "dtype": "Int64"}),
        ("single group", False,
         {"g": [0, 0, 0], "x": [10, 20, 30],
          "q": [0.0, 0.5, 1.0],
          "q_fn": "last", "method": "higher", "mode": "group_by", "dtype": "Int64"}),
        ("constant x per group, differing q", False,
         {"g": [0, 0, 1, 1], "x": [7, 7, 9, 9],
          "q": [0.0, 0.0, 1.0, 1.0],
          "q_fn": "first", "method": "linear", "mode": "group_by", "dtype": "Int64"}),
    ]


def observed(p):
    import polars as pl

    x_dtype = pl.Float64 if p["dtype"] == "Float64" else pl.Int64
    idx = [g * 100 for g in p["g"]]
    df = pl.DataFrame({
        "g": p["g"],
        "idx": pl.Series(idx, dtype=pl.Int64),
        "x": pl.Series(p["x"], dtype=x_dtype),
        "q": pl.Series(p["q"], dtype=pl.Float64),
    })
    q_expr = 0.5 if p["q_fn"] == "literal" else getattr(pl.col("q"), p["q_fn"])()
    expr = pl.col("x").quantile(q_expr, interpolation=p["method"]).alias("v")
    mode = p["mode"]
    if mode == "group_by":
        out = df.group_by("g", maintain_order=True).agg(expr).sort("g")
    elif mode == "lazy_group_by":
        out = df.lazy().group_by("g", maintain_order=True).agg(expr).sort("g").collect()
    elif mode == "over":
        out = df.select("g", expr.over("g")).sort("g")
    elif mode == "dynamic":
        out = df.sort("idx").group_by_dynamic("idx", every="100i", period="100i").agg(expr).sort("idx")
    elif mode == "lazy_dynamic":
        out = df.lazy().sort("idx").group_by_dynamic("idx", every="100i", period="100i").agg(expr).sort("idx").collect()
    elif mode == "rolling":
        out = df.sort("idx").rolling("idx", period="50i").agg(expr).sort("idx")
    elif mode == "lazy_rolling":
        out = df.lazy().sort("idx").rolling("idx", period="50i").agg(expr).sort("idx").collect()
    else:
        raise ValueError(mode)
    return [None if v is None else float(v) for v in out["v"].to_list()]


def expected(p):
    groups = {}
    for g, x, q in zip(p["g"], p["x"], p["q"]):
        groups.setdefault(g, ([], []))[0].append(x)
        groups[g][1].append(q)
    per_g = {}
    for g in sorted(groups):
        xs, qs = groups[g]
        qv = 0.5 if p["q_fn"] == "literal" else _agg_q(qs, p["q_fn"])
        per_g[g] = _quantile_py(xs, qv, p["method"])
    if p["mode"] in ("over", "rolling", "lazy_rolling"):
        return [per_g[g] for g in sorted(p["g"])]
    return [per_g[g] for g in sorted(per_g)]
