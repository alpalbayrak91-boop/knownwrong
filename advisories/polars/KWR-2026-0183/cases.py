"""polars: grouped drop_nulls()/drop_nans() followed by head/tail/slice uses stale offsets after an empty group."""

import math


def cases():
    empty_first = ["d", "c", "c", "a", "c", "a", "b"]
    empty_mid = ["c", "c", "d", "a", "c", "a", "b"]
    empty_last = ["c", "c", "a", "c", "a", "b", "d"]
    return [
        ("drop_nulls().tail(1), empty group first", True,
         {"letters": empty_first, "nrs": [None, 1, 2, 3, 4, 5, 6],
          "cleaner": "drop_nulls", "op": "tail", "k": 1, "dtype": "Int64", "mode": "group_by"}),
        ("drop_nulls().head(1), LazyFrame, empty group middle", True,
         {"letters": empty_mid, "nrs": [1, 2, None, 3, 4, 5, 6],
          "cleaner": "drop_nulls", "op": "head", "k": 1, "dtype": "Int64", "mode": "lazy_group_by"}),
        ("drop_nulls().slice(0, 1), group_by_dynamic, String dtype", True,
         {"letters": ["a", "b", "b", "c", "c"], "nrs": [None, "s1", "s2", "s3", "s4"],
          "cleaner": "drop_nulls", "op": "slice", "k": 1, "dtype": "String", "mode": "dynamic"}),
        ("drop_nans().tail(1), rolling, Float64 dtype", True,
         {"letters": ["a", "b", "b", "c", "c"], "nrs": [float("nan"), 1.0, 2.0, 3.0, 4.0],
          "cleaner": "drop_nans", "op": "tail", "k": 1, "dtype": "Float64", "mode": "rolling"}),
        ("all-null group last in maintained order", False,
         {"letters": empty_last, "nrs": [1, 2, 3, 4, 5, 6, None],
          "cleaner": "drop_nulls", "op": "tail", "k": 1, "dtype": "Int64", "mode": "group_by"}),
        ("plain tail keeps nulls", False,
         {"letters": empty_first, "nrs": [None, 1, 2, 3, 4, 5, 6],
          "cleaner": "none", "op": "tail", "k": 1, "dtype": "Int64", "mode": "group_by"}),
        ("drop_nulls().last() scalar reduction", False,
         {"letters": empty_first, "nrs": [None, 1, 2, 3, 4, 5, 6],
          "cleaner": "drop_nulls", "op": "last", "k": 1, "dtype": "Int64", "mode": "group_by"}),
        ("filter(>0).tail(1) unaffected", False,
         {"letters": empty_first, "nrs": [-5, 1, 2, 3, 4, 5, 6],
          "cleaner": "filter", "op": "tail", "k": 1, "dtype": "Int64", "mode": "group_by"}),
    ]


def observed(p):
    import polars as pl

    dtype_map = {"Int64": pl.Int64, "Float64": pl.Float64, "String": pl.String}
    order_map = {}
    for k in p["letters"]:
        if k not in order_map:
            order_map[k] = len(order_map) * 100
    idx = [order_map[k] for k in p["letters"]]
    df = pl.DataFrame({
        "letters": p["letters"],
        "idx": pl.Series(idx, dtype=pl.Int64),
        "nrs": pl.Series(p["nrs"], dtype=dtype_map[p["dtype"]]),
    })
    expr = pl.col("nrs")
    if p["cleaner"] == "drop_nulls":
        expr = expr.drop_nulls()
    elif p["cleaner"] == "drop_nans":
        expr = expr.drop_nans()
    elif p["cleaner"] == "filter":
        expr = expr.filter(pl.col("nrs") > 0)
    if p["op"] == "tail":
        expr = expr.tail(p["k"])
    elif p["op"] == "head":
        expr = expr.head(p["k"])
    elif p["op"] == "slice":
        expr = expr.slice(0, p["k"])
    elif p["op"] == "last":
        expr = expr.last()
    elif p["op"] == "first":
        expr = expr.first()
    mode = p.get("mode", "group_by")
    if mode == "group_by":
        out = df.group_by("letters", maintain_order=True).agg(expr).sort("letters")
        return [out["letters"].to_list(), out["nrs"].to_list()]
    if mode == "lazy_group_by":
        out = df.lazy().group_by("letters", maintain_order=True).agg(expr).collect().sort("letters")
        return [out["letters"].to_list(), out["nrs"].to_list()]
    if mode == "dynamic":
        inv = {v: k for k, v in order_map.items()}
        out = df.sort("idx").group_by_dynamic("idx", every="100i", period="100i").agg(expr)
        pairs = sorted((inv[i], v) for i, v in zip(out["idx"].to_list(), out["nrs"].to_list()))
        return [[x[0] for x in pairs], [x[1] for x in pairs]]
    if mode == "rolling":
        out = df.sort("idx").rolling("idx", period="50i").agg(expr)
        df_s = df.sort("idx")
        by_key = {}
        for k, v in zip(df_s["letters"].to_list(), out["nrs"].to_list()):
            by_key.setdefault(k, v)
        keys = sorted(by_key)
        return [keys, [by_key[k] for k in keys]]
    raise ValueError(mode)


def _clean_group(vals, cleaner):
    if cleaner == "drop_nulls":
        return [v for v in vals if v is not None]
    if cleaner == "drop_nans":
        return [v for v in vals if v is None or not (isinstance(v, float) and math.isnan(v))]
    if cleaner == "filter":
        return [v for v in vals if v is not None and ((isinstance(v, float) and math.isnan(v)) or v > 0)]
    return list(vals)


def expected(p):
    groups = {}
    for letter, value in zip(p["letters"], p["nrs"]):
        groups.setdefault(letter, []).append(value)
    letters = sorted(groups)
    values = []
    for letter in letters:
        g = _clean_group(groups[letter], p["cleaner"])
        if p["op"] == "tail":
            values.append(g[-p["k"]:] if p["k"] > 0 else [])
        elif p["op"] == "head":
            values.append(g[:p["k"]])
        elif p["op"] == "slice":
            values.append(g[:p["k"]])
        elif p["op"] == "last":
            values.append(g[-1] if g else None)
        elif p["op"] == "first":
            values.append(g[0] if g else None)
    return [letters, values]
