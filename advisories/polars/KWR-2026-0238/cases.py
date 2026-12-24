"""polars: struct.with_fields misassigns a window-derived field under over() or group_by().agg()."""
import math


def cases():
    return [
        ("two groups, ewm_mean base field", True,
         {"g": ["a"] * 5 + ["b"] * 5,
          "x": [1.0, 2.0, 3.0, 4.0, 5.0, -1.0, -2.0, -3.0, -4.0, -5.0],
          "mode": "ewm", "derive": "sign", "over": True, "rebuilt": False}),
        ("three groups, ewm_mean base field", True,
         {"g": ["a"] * 3 + ["b"] * 3 + ["c"] * 3,
          "x": [1.0, 2.0, 3.0, -1.0, -2.0, -3.0, 4.0, 5.0, 6.0],
          "mode": "ewm", "derive": "sign", "over": True, "rebuilt": False}),
        ("two groups, rolling_mean base field", True,
         {"g": ["a"] * 4 + ["b"] * 4,
          "x": [1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0],
          "mode": "rolling", "derive": "sign", "over": True, "rebuilt": False}),
        ("two groups interleaved, cum_sum base field", True,
         {"g": ["a", "a", "b", "a", "b", "b"],
          "x": [1.0, 2.0, 10.0, 3.0, 20.0, 30.0],
          "mode": "cum_sum", "derive": "abs", "over": True, "rebuilt": False}),
        ("two groups interleaved, shift base field", True,
         {"g": ["a", "a", "b", "a", "b", "b"],
          "x": [1.0, 2.0, 10.0, 3.0, 20.0, 30.0],
          "mode": "shift", "derive": "abs", "over": True, "rebuilt": False}),
        ("one group, ewm_mean base field", True,
         {"g": ["a"] * 5,
          "x": [1.0, 2.0, 3.0, 4.0, 5.0],
          "mode": "ewm", "derive": "sign", "over": True, "rebuilt": False}),
        ("group_by().agg() with cum_sum base field", True,
         {"g": ["a", "a", "b", "a", "b", "b"],
          "x": [1.0, 2.0, 10.0, 3.0, 20.0, 30.0],
          "mode": "cum_sum", "derive": "abs", "over": False, "group_by": True, "rebuilt": False}),
        ("one row per group, cum_sum base field", False,
         {"g": ["a", "b", "c"],
          "x": [1.0, -2.0, 3.0],
          "mode": "cum_sum", "derive": "abs", "over": True, "rebuilt": False}),
        ("without over, ewm_mean uses the whole column", False,
         {"g": ["a"] * 5 + ["b"] * 5,
          "x": [1.0, 2.0, 3.0, 4.0, 5.0, -1.0, -2.0, -3.0, -4.0, -5.0],
          "mode": "ewm", "derive": "sign", "over": False, "rebuilt": False}),
        ("without over, rolling_mean uses the whole column", False,
         {"g": ["a"] * 4 + ["b"] * 4,
          "x": [1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0],
          "mode": "rolling", "derive": "sign", "over": False, "rebuilt": False}),
        ("struct rebuilt from struct.field under over", False,
         {"g": ["a"] * 5 + ["b"] * 5,
          "x": [1.0, 2.0, 3.0, 4.0, 5.0, -1.0, -2.0, -3.0, -4.0, -5.0],
          "mode": "ewm", "derive": "sign", "over": True, "rebuilt": True}),
    ]


def _ewm_mean(xs, span, min_samples):
    alpha = 2.0 / (span + 1.0)
    beta = 1.0 - alpha
    out, num, den = [], 0.0, 0.0
    for i, x in enumerate(xs):
        num = x + beta * num
        den = 1.0 + beta * den
        out.append(None if i + 1 < min_samples else num / den)
    return out


def _rolling_mean(xs, window):
    out = []
    for i in range(len(xs)):
        if i + 1 < window:
            out.append(None)
        else:
            out.append(sum(xs[i + 1 - window:i + 1]) / window)
    return out


def _cum_sum(xs):
    out, acc = [], 0.0
    for x in xs:
        acc += x
        out.append(acc)
    return out


def _shift(xs):
    return [None, *xs[:-1]] if xs else []


def _diff(xs):
    if not xs:
        return []
    return [None, *(xs[i] - xs[i - 1] for i in range(1, len(xs)))]


def _window(xs, mode):
    if mode == "rolling":
        return _rolling_mean(xs, 2)
    if mode == "cum_sum":
        return _cum_sum(xs)
    if mode == "shift":
        return _shift(xs)
    if mode == "diff":
        return _diff(xs)
    if mode == "plain":
        return list(xs)
    return _ewm_mean(xs, 2, 2)


def _derive(v, kind):
    if v is None:
        return None
    if kind == "abs":
        return abs(v)
    return 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)


def expected(p):
    # Documented rule: over() and group_by().agg() compute expressions over each
    # group, and with_fields derives a field from the struct's own per-row value.
    g, x = p["g"], p["x"]
    derive = p.get("derive", "sign")
    if p.get("group_by"):
        groups = {}
        for i, key in enumerate(g):
            groups.setdefault(key, []).append(i)
        out = []
        for indices in groups.values():
            values = _window([x[i] for i in indices], p["mode"])
            out.extend(_derive(v, derive) for v in values)
        return out
    if not p["over"]:
        base = _window(x, p["mode"])
    else:
        base = [None] * len(x)
        groups = {}
        for i, key in enumerate(g):
            groups.setdefault(key, []).append(i)
        for indices in groups.values():
            values = _window([x[i] for i in indices], p["mode"])
            for i, value in zip(indices, values):
                base[i] = value
    return [_derive(v, derive) for v in base]


def observed(p):
    import polars as pl

    df = pl.DataFrame({"g": p["g"], "x": p["x"]}, schema={"g": pl.String, "x": pl.Float64})
    mode = p["mode"]
    derive = p.get("derive", "sign")
    if mode == "rolling":
        v = pl.col("x").rolling_mean(window_size=2)
    elif mode == "cum_sum":
        v = pl.col("x").cum_sum()
    elif mode == "shift":
        v = pl.col("x").shift(1)
    elif mode == "diff":
        v = pl.col("x").diff()
    elif mode == "plain":
        v = pl.col("x")
    else:
        v = pl.col("x").ewm_mean(span=2, min_samples=2)

    if p["rebuilt"]:
        d = v.abs() if derive == "abs" else v.sign()
        ext = pl.struct(v.alias("v"), d.alias("sgn")).alias("m")
    else:
        f = pl.field("v").abs() if derive == "abs" else pl.field("v").sign()
        ext = pl.struct(v.alias("v")).struct.with_fields(f.alias("sgn")).alias("m")

    if p.get("group_by"):
        out = df.group_by("g", maintain_order=True).agg(ext).explode("m").unnest("m")
    else:
        expr = ext.over("g") if p["over"] else ext
        out = df.select("g", expr).unnest("m")
    return [None if val is None else float(val) for val in out["sgn"].to_list()]


def same(a, b):
    # Allow tiny floating-point rounding difference between Python and Rust ewm_mean/rolling_mean.
    if len(a) != len(b):
        return False
    for u, v in zip(a, b):
        if u is None or v is None:
            if u is not v:
                return False
        elif not math.isclose(u, v, rel_tol=1e-9, abs_tol=1e-12):
            return False
    return True
