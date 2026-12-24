import random


def sample(rng: random.Random):
    mode = rng.choice(["direct", "direct", "direct", "cross", "cross_rewritten"])
    engine = rng.choice(["streaming", "streaming", "in-memory"])
    if mode in ("cross", "cross_rewritten"):
        return {
            "mode": mode,
            "how": "cross",
            "key": "is_in",
            "side": "both",
            "match": rng.choice([True, True, False]),
            "engine": engine,
        }
    how = rng.choice(["inner", "left", "right", "full", "semi", "anti"])
    key = rng.choice(["is_in", "is_in", "replace", "arith", "plain"])
    side = rng.choice(["both", "left", "right"]) if key in ("is_in", "replace") else "both"
    match = rng.choice([True, True, False])
    return {"mode": mode, "how": how, "key": key, "side": side, "match": match, "engine": engine}


def applies(p):
    if p["engine"] != "streaming":
        return False
    if p["mode"] == "cross_rewritten":
        return False
    if p["mode"] == "cross":
        return p["match"]
    if p["key"] not in ("is_in", "replace"):
        return False
    if p["how"] in ("semi", "anti") and p["side"] == "right":
        return False
    # Zero surviving rows only possible for inner / semi / anti when match=False
    if not p["match"] and p["how"] in ("inner", "semi", "anti"):
        return False
    return True


def workaround(p):
    import polars as pl

    mode = p["mode"]
    how = p["how"]
    key = p["key"]
    side = p.get("side", "both")
    match = p.get("match", True)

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
        return lf.select(["l_loc", "r_loc", "l_val", "r_val"]).collect(engine="in-memory").columns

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

    return left.join(right, left_on=lk, right_on=rk, how=how).collect(engine="in-memory").columns
