"""polars join_where and join drop rows past index 0 when an equi-join key is a scalar literal."""


def _encode_flag(vals, dtype):
    if dtype == "str":
        return [{0: "a", 1: "b", 99: "z"}[v] for v in vals]
    if dtype == "f64":
        return [float(v) for v in vals]
    return vals


def cases():
    left = {"id": [1, 2, 3], "value_left": [10, 20, 30], "flag": [1, 0, 1]}
    right = {"id": [1, 2, 3], "value_right": [5, 5, 25], "flag": [1, 0, 1]}
    left4 = {"id": [1, 2, 3, 4], "value_left": [10, 20, 30, 40], "flag": [1, 0, 1, 0]}
    right4 = {"id": [1, 2, 3, 4], "value_right": [5, 5, 25, 35], "flag": [1, 0, 1, 0]}
    return [
        ("join_where: equality to Int32 literal 1", True,
         {"mode": "join_where", "left": left, "right": right, "op": "eq", "literal": 1, "lazy": False, "dtype": "i32"}),
        ("join_where: LazyFrame String equality to literal", True,
         {"mode": "join_where", "left": left, "right": right, "op": "eq", "literal": 0, "lazy": True, "dtype": "str"}),
        ("join: left_on=col, right_on=pl.lit", True,
         {"mode": "join_lit_right", "left": left4, "right": right4, "op": "eq", "literal": 1, "lazy": False, "dtype": "i64"}),
        ("join: left_on=pl.lit, right_on=pl.lit", True,
         {"mode": "join_lit_both", "left": left, "right": right, "op": "eq", "literal": 1, "lazy": False, "dtype": "i32"}),
        ("join_where: equality to a column containing literal 1", False,
         {"mode": "join_where", "left": left, "right": right, "op": "eq_column", "literal": 1, "lazy": False, "dtype": "i32"}),
        ("join_where: eq_missing against literal 1", False,
         {"mode": "join_where", "left": left, "right": right, "op": "eq_missing", "literal": 1, "lazy": False, "dtype": "i32"}),
        ("join_where: 1-row left, 3-row right (only row 0 exists)", False,
         {"mode": "join_where", "left": {"id": [1], "value_left": [10], "flag": [1]},
          "right": right, "op": "eq", "literal": 1, "lazy": False, "dtype": "i32"}),
    ]


def observed(p):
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
        out = left.lazy().join(right.lazy(), left_on=lit_expr, right_on=lit_expr).collect() if lazy else left.join(right, left_on=lit_expr, right_on=lit_expr)
    elif mode == "join_lit_right":
        out = left.lazy().join(right.lazy(), left_on="flag", right_on=lit_expr).collect() if lazy else left.join(right, left_on="flag", right_on=lit_expr)
    elif mode == "join_lit_left":
        out = left.lazy().join(right.lazy(), left_on=lit_expr, right_on="flag").collect() if lazy else left.join(right, left_on=lit_expr, right_on="flag")
    else:
        flag_right = pl.col("flag_right").cast(pl_dtype)
        raw_lit = lit_val if dtype_name != "i64" else lit_expr
        if p["op"] == "eq":
            cond = flag_right == raw_lit
        elif p["op"] == "eq_missing":
            cond = flag_right.eq_missing(raw_lit)
        else:
            left = left.with_columns(lit_expr.alias("literal_test"))
            cond = flag_right == pl.col("literal_test")
        preds = [cond]
        if p.get("use_ineq", True):
            preds.insert(0, pl.col("value_left") > pl.col("value_right"))
        out = left.lazy().join_where(right.lazy(), *preds).collect() if lazy else left.join_where(right, *preds)

    pairs = sorted(zip(out["id"].to_list(), out["id_right"].to_list()))
    return [list(pair) for pair in pairs]


def expected(p):
    left, right = p["left"], p["right"]
    mode = p.get("mode", "join_where")
    if mode == "join_lit_both":
        return sorted([left["id"][i], right["id"][j]]
                      for i in range(len(left["id"]))
                      for j in range(len(right["id"])))
    if mode == "join_lit_right":
        return sorted([left["id"][i], right["id"][j]]
                      for i in range(len(left["id"]))
                      for j in range(len(right["id"]))
                      if left["flag"][i] == p["literal"])
    if mode == "join_lit_left":
        return sorted([left["id"][i], right["id"][j]]
                      for i in range(len(left["id"]))
                      for j in range(len(right["id"]))
                      if right["flag"][j] == p["literal"])
    use_ineq = p.get("use_ineq", True)
    pairs = []
    for i in range(len(left["id"])):
        for j in range(len(right["id"])):
            if use_ineq and not (left["value_left"][i] > right["value_right"][j]):
                continue
            if right["flag"][j] == p["literal"]:
                pairs.append([left["id"][i], right["id"][j]])
    return sorted(pairs)
