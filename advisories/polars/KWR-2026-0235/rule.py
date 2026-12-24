import random


def _encode_flag(vals, dtype):
    if dtype == "str":
        return [{0: "a", 1: "b", 99: "z"}[v] for v in vals]
    if dtype == "f64":
        return [float(v) for v in vals]
    return vals


def sample(rng: random.Random):
    n_left = rng.randint(1, 4)
    n_right = rng.randint(1, 4)
    left = {
        "id": list(range(1, n_left + 1)),
        "value_left": [rng.choice([5, 10, 20, 30, 40]) for _ in range(n_left)],
        "flag": [rng.choice([0, 1]) for _ in range(n_left)],
    }
    right = {
        "id": list(range(1, n_right + 1)),
        "value_right": [rng.choice([5, 10, 20, 30]) for _ in range(n_right)],
        "flag": [rng.choice([0, 1]) for _ in range(n_right)],
    }
    mode = rng.choice(["join_where", "join_where", "join_lit_both", "join_lit_right", "join_lit_left"])
    op = "eq" if mode != "join_where" else rng.choice(["eq", "eq", "eq_column", "eq_missing"])
    return {
        "mode": mode,
        "left": left,
        "right": right,
        "op": op,
        "literal": rng.choice([0, 1, 99]),
        "use_ineq": rng.choice([True, False]),
        "lazy": rng.choice([True, False]),
        "dtype": rng.choice(["i32", "i64", "f64", "str"]),
    }


def applies(p):
    left, right = p["left"], p["right"]
    mode = p.get("mode", "join_where")
    if mode == "join_lit_both":
        return len(left["id"]) > 0 and len(right["id"]) > 0 and (len(left["id"]) >= 2 or len(right["id"]) >= 2)
    if mode == "join_lit_right":
        return len(right["id"]) >= 2 and any(f == p["literal"] for f in left["flag"])
    if mode == "join_lit_left":
        return len(left["id"]) >= 2 and any(f == p["literal"] for f in right["flag"])
    if p["op"] != "eq":
        return False
    use_ineq = p.get("use_ineq", True)
    for i in range(1, len(left["id"])):
        for j in range(len(right["id"])):
            if use_ineq and not (left["value_left"][i] > right["value_right"][j]):
                continue
            if right["flag"][j] == p["literal"]:
                return True
    return False


def workaround(p):
    import polars as pl

    dtype_name = p.get("dtype", "i32")
    pl_dtype = {"i32": pl.Int32, "i64": pl.Int64, "f64": pl.Float64, "str": pl.String}[dtype_name]
    ldata = dict(p["left"], flag=_encode_flag(p["left"]["flag"], dtype_name))
    rdata = dict(p["right"], flag=_encode_flag(p["right"]["flag"], dtype_name))
    lit_val = _encode_flag([p["literal"]], dtype_name)[0]
    left = pl.DataFrame(ldata).with_columns(pl.col("flag").cast(pl_dtype))
    right = pl.DataFrame(rdata).with_columns(pl.col("flag").cast(pl_dtype))
    mode = p.get("mode", "join_where")
    lazy = p.get("lazy", False)
    lit_expr = pl.lit(lit_val, dtype=pl_dtype)

    if mode == "join_lit_both":
        left = left.with_columns(lit_expr.alias("_k"))
        right = right.with_columns(lit_expr.alias("_k"))
        out = left.lazy().join(right.lazy(), on="_k").drop("_k").collect() if lazy else left.join(right, on="_k").drop("_k")
    elif mode == "join_lit_right":
        right = right.with_columns(lit_expr.alias("_k"))
        out = left.lazy().join(right.lazy(), left_on="flag", right_on="_k").collect() if lazy else left.join(right, left_on="flag", right_on="_k")
    elif mode == "join_lit_left":
        left = left.with_columns(lit_expr.alias("_k"))
        out = left.lazy().join(right.lazy(), left_on="_k", right_on="flag").collect() if lazy else left.join(right, left_on="_k", right_on="flag")
    else:
        left = left.with_columns(lit_expr.alias("_lit"))
        cond = pl.col("flag_right").cast(pl_dtype) == pl.col("_lit")
        preds = [cond]
        if p.get("use_ineq", True):
            preds.insert(0, pl.col("value_left") > pl.col("value_right"))
        out = left.lazy().join_where(right.lazy(), *preds).collect() if lazy else left.join_where(right, *preds)
    pairs = sorted(zip(out["id"].to_list(), out["id_right"].to_list()))
    return [list(pair) for pair in pairs]
