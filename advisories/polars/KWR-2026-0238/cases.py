"""polars: struct.with_fields misassigns a window-derived field under over()."""
import math


def cases():
    return [
        ("two groups, ewm_mean base field", True,
         {"g": ["a"] * 5 + ["b"] * 5,
          "x": [1.0, 2.0, 3.0, 4.0, 5.0, -1.0, -2.0, -3.0, -4.0, -5.0],
          "mode": "ewm", "over": True, "rebuilt": False}),
        ("three groups, ewm_mean base field", True,
         {"g": ["a"] * 3 + ["b"] * 3 + ["c"] * 3,
          "x": [1.0, 2.0, 3.0, -1.0, -2.0, -3.0, 4.0, 5.0, 6.0],
          "mode": "ewm", "over": True, "rebuilt": False}),
        ("two groups, rolling_mean base field", True,
         {"g": ["a"] * 4 + ["b"] * 4,
          "x": [1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0],
          "mode": "rolling", "over": True, "rebuilt": False}),
        ("one group, ewm_mean base field", True,
         {"g": ["a"] * 5,
          "x": [1.0, 2.0, 3.0, 4.0, 5.0],
          "mode": "ewm", "over": True, "rebuilt": False}),
        ("without over, ewm_mean uses the whole column", False,
         {"g": ["a"] * 5 + ["b"] * 5,
          "x": [1.0, 2.0, 3.0, 4.0, 5.0, -1.0, -2.0, -3.0, -4.0, -5.0],
          "mode": "ewm", "over": False, "rebuilt": False}),
        ("without over, rolling_mean uses the whole column", False,
         {"g": ["a"] * 4 + ["b"] * 4,
          "x": [1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0],
          "mode": "rolling", "over": False, "rebuilt": False}),
        ("struct rebuilt from struct.field under over", False,
         {"g": ["a"] * 5 + ["b"] * 5,
          "x": [1.0, 2.0, 3.0, 4.0, 5.0, -1.0, -2.0, -3.0, -4.0, -5.0],
          "mode": "ewm", "over": True, "rebuilt": True}),
    ]


def _ewm_mean(xs, span, min_samples):
    # With adjust=True (the default), observation t-i has weight
    # (1-alpha)**i, where alpha = 2/(span+1). These recurrences form
    # the corresponding weighted sum and sum of weights.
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


def _window(xs, mode):
    if mode == "rolling":
        return _rolling_mean(xs, 2)
    return _ewm_mean(xs, 2, 2)


def _sign(v):
    if v is None:
        return None
    return 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)


def expected(p):
    # Documented rule: over() computes expressions "over the given groups",
    # while with_fields adds fields to the struct. Thus sgn must be sign(v)
    # on each original row, with v's window restarted per group only under
    # over(); without over(), the window instead runs over the whole column.
    g, x = p["g"], p["x"]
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
    return [_sign(v) for v in base]


def observed(p):
    import polars as pl

    df = pl.DataFrame({"g": p["g"], "x": p["x"]})
    if p["mode"] == "rolling":
        s = pl.struct(v=pl.col("x").rolling_mean(window_size=2))
    else:
        s = pl.struct(v=pl.col("x").ewm_mean(span=2, min_samples=2))

    if p["rebuilt"]:
        ext = pl.struct(
            s.struct.field("v"),
            s.struct.field("v").sign().alias("sgn"),
        ).alias("m")
    else:
        ext = s.struct.with_fields(
            pl.field("v").sign().alias("sgn")
        ).alias("m")

    expr = ext.over("g") if p["over"] else ext
    out = df.select("g", expr).unnest("m")
    return [None if v is None else float(v) for v in out["sgn"].to_list()]


def same(a, b):
    if len(a) != len(b):
        return False
    for u, v in zip(a, b):
        if u is None or v is None:
            if u is not v:
                return False
        elif not math.isclose(u, v, rel_tol=1e-9, abs_tol=1e-12):
            return False
    return True
