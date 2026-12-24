"""polars join_where / cross+filter evaluates non-elementwise predicates per batch in the in-memory engine."""


def cases():
    return [
        ("join_where a == len, 4x4", True,
         {"a": [0, 1, 2, 16], "b": [0, 1, 2, 16], "pred": "len"}),
        ("join_where a < len, 4x4", True,
         {"a": [1, 5, 10, 20], "b": [1, 2, 3, 4], "pred": "lt_len"}),
        ("cross+filter a == len with explicit maintain_order='none'", True,
         {"a": [2, 6], "b": [1, 2, 6], "pred": "len", "mode": "cross_filter", "maintain_order": "none"}),
        ("eager DataFrame.join_where a == len", True,
         {"a": [0, 1, 2, 16], "b": [0, 1, 2, 16], "pred": "len", "mode": "eager"}),
        ("join_where a == a.n_unique(), 4x4", True,
         {"a": [1, 2, 3, 4], "b": [1, 2, 3, 4], "pred": "nunique"}),
        ("join_where a == a.max(), 2x2", True,
         {"a": [1, 5], "b": [10, 20], "pred": "max"}),
        ("a == b, elementwise", False,
         {"a": [0, 1, 2, 16], "b": [0, 1, 2, 16], "pred": "eq"}),
        ("a < b, elementwise", False,
         {"a": [0, 1, 2, 16], "b": [0, 1, 2, 16], "pred": "lt"}),
        ("a == len, single row 1x1", False,
         {"a": [1], "b": [1], "pred": "len"}),
        ("streaming engine", False,
         {"a": [0, 1, 2, 16], "b": [0, 1, 2, 16], "pred": "len", "engine": "streaming"}),
        ("cross+filter with maintain_order=left", False,
         {"a": [0, 1, 2, 16], "b": [0, 1, 2, 16], "pred": "len", "mode": "cross_filter", "maintain_order": "left"}),
    ]


def observed(p):
    import polars as pl

    pred = p["pred"]
    if pred == "len":
        cond = pl.col("a") == pl.len()
    elif pred == "lt_len":
        cond = pl.col("a") < pl.len()
    elif pred == "nunique":
        cond = pl.col("a") == pl.col("a").n_unique()
    elif pred == "max":
        cond = pl.col("a") == pl.col("a").max()
    elif pred == "eq":
        cond = pl.col("a") == pl.col("b")
    else:
        cond = pl.col("a") < pl.col("b")

    mode = p.get("mode", "join_where")
    if mode == "eager":
        out = pl.DataFrame({"a": p["a"]}).join_where(pl.DataFrame({"b": p["b"]}), cond)
    else:
        left = pl.LazyFrame({"a": p["a"]})
        right = pl.LazyFrame({"b": p["b"]})
        if mode == "cross_filter":
            kw_j = {"how": "cross"}
            if p.get("maintain_order") is not None:
                kw_j["maintain_order"] = p["maintain_order"]
            q = left.join(right, **kw_j).filter(cond)
        else:
            q = left.join_where(right, cond)
        engine = p.get("engine", "in-memory")
        out = q.collect(engine=engine)
    return sorted([int(a), int(b)] for a, b in zip(out["a"].to_list(), out["b"].to_list()))


def expected(p):
    a_vals, b_vals = p["a"], p["b"]
    n = len(a_vals) * len(b_vals)
    nuniq = len(set(a_vals)) if b_vals else 0
    amax = max(a_vals) if (a_vals and b_vals) else None
    rows = []
    for a in a_vals:
        for b in b_vals:
            pred = p["pred"]
            if pred == "len":
                keep = a == n
            elif pred == "lt_len":
                keep = a < n
            elif pred == "nunique":
                keep = a == nuniq
            elif pred == "max":
                keep = a == amax
            elif pred == "eq":
                keep = a == b
            else:
                keep = a < b
            if keep:
                rows.append([int(a), int(b)])
    return sorted(rows)
