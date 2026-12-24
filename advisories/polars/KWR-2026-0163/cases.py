"""polars streaming joins with is_in or replace key expressions leak _POLARS_TMP_* columns and drop right payload."""


def cases():
    return [
        ("inner join, is_in on both keys, streaming", True,
         {"mode": "direct", "how": "inner", "key": "is_in", "engine": "streaming", "side": "both", "match": True}),
        ("semi join, is_in on both keys, streaming", True,
         {"mode": "direct", "how": "semi", "key": "is_in", "engine": "streaming", "side": "both", "match": True}),
        ("anti join, is_in with surviving row, streaming", True,
         {"mode": "direct", "how": "anti", "key": "is_in", "engine": "streaming", "side": "both", "match": True}),
        ("inner join, replace on left key, streaming", True,
         {"mode": "direct", "how": "inner", "key": "replace", "engine": "streaming", "side": "left", "match": True}),
        ("cross join + is_in eq filter, select all four", True,
         {"mode": "cross", "how": "cross", "key": "is_in", "engine": "streaming", "side": "both", "match": True}),
        ("inner join, is_in, in-memory", False,
         {"mode": "direct", "how": "inner", "key": "is_in", "engine": "in-memory", "side": "both", "match": True}),
        ("inner join, plain column keys, streaming", False,
         {"mode": "direct", "how": "inner", "key": "plain", "engine": "streaming", "side": "both", "match": True}),
        ("inner join, arithmetic keys (a+1), streaming", False,
         {"mode": "direct", "how": "inner", "key": "arith", "engine": "streaming", "side": "both", "match": True}),
        ("cross join + is_in eq filter, zero surviving rows", False,
         {"mode": "cross", "how": "cross", "key": "is_in", "engine": "streaming", "side": "both", "match": False}),
        ("cross join + rewritten (s & d) | (~s & ~d)", False,
         {"mode": "cross_rewritten", "how": "cross", "key": "is_in", "engine": "streaming", "side": "both", "match": True}),
    ]


def observed(p):
    import polars as pl

    mode = p["mode"]
    how = p["how"]
    key = p["key"]
    side = p.get("side", "both")
    match = p.get("match", True)
    engine = p["engine"]

    if mode in ("cross", "cross_rewritten"):
        l_loc = ["L1"] if match else ["L9"]
        left = pl.LazyFrame({"l_loc": l_loc, "l_val": [1]})
        right = pl.LazyFrame({"r_loc": ["L2"], "r_val": [2]})
        s = pl.col("l_loc").is_in(["L1", "L2"])
        d = pl.col("r_loc").is_in(["L1", "L2"])
        lf = left.join(right, how="cross")
        if mode == "cross_rewritten":
            lf = lf.filter((s & d) | (~s & ~d))
        else:
            lf = lf.filter(s == d)
        return lf.select(["l_loc", "r_loc", "l_val", "r_val"]).collect(engine=engine).columns

    # Direct join mode
    if how == "anti":
        left = pl.LazyFrame({"a": [1, 9], "x": [10, 90]})
        if key == "is_in" and side == "left":
            right = pl.LazyFrame({"b": [True, True], "y": [100, 200]}) if match else pl.LazyFrame({"b": [True, False], "y": [100, 200]})
        else:
            right = pl.LazyFrame({"b": [1, 1], "y": [100, 200]}) if match else pl.LazyFrame({"b": [1, 2], "y": [100, 200]})
    else:
        left = pl.LazyFrame({"a": [1, 9], "x": [10, 90]})
        if key == "is_in" and side == "left":
            right = pl.LazyFrame({"b": [True, False], "y": [100, 200]}) if match else pl.LazyFrame({"b": [True, True], "y": [100, 200]})
            if not match:
                left = pl.LazyFrame({"a": [9, 9], "x": [10, 90]})
        elif key == "is_in" and not match:
            left = pl.LazyFrame({"a": [1, 1], "x": [10, 90]})
            right = pl.LazyFrame({"b": [3, 4], "y": [100, 200]})
        else:
            right = pl.LazyFrame({"b": [1, 2], "y": [100, 200]}) if match else pl.LazyFrame({"b": [3, 4], "y": [100, 200]})

    if key == "is_in":
        lk = pl.col("a").is_in([1]) if side in ("left", "both") else pl.col("a")
        rk = pl.col("b").is_in([1]) if side in ("right", "both") else pl.col("b")
        if side == "right":
            left = left.with_columns(pl.col("a").is_in([1]))
    elif key == "replace":
        lk = pl.col("a").replace(9, 2) if side in ("left", "both") else pl.col("a")
        rk = pl.col("b").replace(9, 2) if side in ("right", "both") else pl.col("b")
    elif key == "arith":
        lk = pl.col("a") + 1
        rk = pl.col("b") + 1
    else:
        lk = "a"
        rk = "b"

    return left.join(right, left_on=lk, right_on=rk, how=how).collect(engine=engine).columns


def expected(p):
    # A join returns left columns (plus right columns for non-semi/anti joins), never _POLARS_TMP_* columns.
    if p["mode"] in ("cross", "cross_rewritten"):
        return ["l_loc", "r_loc", "l_val", "r_val"]
    if p["how"] in ("semi", "anti"):
        return ["a", "x"]
    if p["key"] == "plain":
        if p["how"] == "full":
            return ["a", "x", "b", "y"]
        if p["how"] == "right":
            return ["x", "b", "y"]
        return ["a", "x", "y"]
    return ["a", "x", "b", "y"]
