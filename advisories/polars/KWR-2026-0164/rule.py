import random


def sample(rng: random.Random):
    n = rng.choice([0, 1, 2, 3, 4, 5])
    dtype_kind = rng.choice(["str", "int"])
    if dtype_kind == "str" or n == 0:
        pool = ["a", "b", "c"]
        groups = [rng.choice(pool) for _ in range(n)]
        ow_mode = rng.choice(["lit", "upper"])
        replacement = rng.choice(["x", "y", "a"]) if ow_mode == "lit" else None
        fval = rng.choice(["x", "y", "a", "b", "A", "B"])
    else:
        groups = [rng.choice([1, 2, 3]) for _ in range(n)]
        ow_mode = rng.choice(["lit", "add1"])
        replacement = rng.choice([10, 20, 1]) if ow_mode == "lit" else None
        fval = rng.choice([1, 2, 3, 4, 10, 20])

    values = [rng.randint(-10, 20) for _ in range(n)]
    row_ids = list(range(n))
    group2 = [rng.choice(["p", "q"]) for _ in range(n)]
    two_diff = rng.random() < 0.15
    over_cols = ["group", "group2"] if (not two_diff and rng.random() < 0.2) else "group"
    method = rng.choice(["with_columns", "with_columns", "select", "separate"])
    win_fn = rng.choice(["sum", "mean", "count", "cum_sum"])
    overwrite = rng.choice(["group", "group", "value", None])
    if overwrite == "value":
        ow_mode = rng.choice(["lit", "add1"])
        replacement = rng.choice([0, 5, 999]) if ow_mode == "lit" else None
    filter_col = rng.choice(["group", "group", "row_id", "value"])
    if filter_col == "row_id":
        fval = rng.choice([0, 1, 2])
    elif filter_col == "value":
        fval = rng.choice([0, 5, 999])
    filter_op = rng.choice(["eq", "ne", "is_in"])
    ow_before = rng.random() < 0.25 if method != "separate" else False

    return {
        "group": groups,
        "group2": group2,
        "value": values,
        "row_id": row_ids,
        "method": method,
        "win_fn": win_fn,
        "overwrite": overwrite,
        "ow_mode": ow_mode,
        "replacement": replacement,
        "over_cols": over_cols,
        "two_windows_diff_key": two_diff,
        "ow_before": ow_before,
        "filter_column": filter_col,
        "filter_op": filter_op,
        "filter_value": fval,
    }


def applies(p):
    if p.get("method") == "separate":
        return False
    if p.get("two_windows_diff_key"):
        return False
    if p.get("overwrite") is None:
        return False
    over_cols = p.get("over_cols", "group")
    keys = set(over_cols) if isinstance(over_cols, list) else {over_cols}
    return p["overwrite"] in keys and p["filter_column"] == p["overwrite"]


def workaround(p):
    import polars as pl

    data = {
        "group": pl.Series("group", p["group"], dtype=pl.String) if not p["group"] else p["group"],
        "value": pl.Series("value", p["value"], dtype=pl.Int64) if not p["value"] else p["value"],
        "row_id": pl.Series("row_id", p["row_id"], dtype=pl.Int64) if not p["row_id"] else p["row_id"],
    }
    if "group2" in p:
        data["group2"] = pl.Series("group2", p["group2"], dtype=pl.String) if not p["group2"] else p["group2"]
    df = pl.LazyFrame(data)
    win_fn = p.get("win_fn", "sum")
    method = p.get("method", "with_columns")
    ow_mode = p.get("ow_mode", "lit")
    over_cols = p.get("over_cols", "group")
    filter_op = p.get("filter_op", "eq")

    col = pl.col("value")
    w_base = {"sum": col.sum, "mean": col.mean, "count": col.count, "cum_sum": col.cum_sum}[win_fn]()
    w1 = w_base.over(over_cols).alias("group_stat")
    wins = [w1]
    if p.get("two_windows_diff_key"):
        wins.append(pl.col("value").sum().over("group2").alias("group_stat2"))

    ow_exprs = []
    if p["overwrite"] is not None:
        ow = p["overwrite"]
        if ow_mode == "upper":
            ow_exprs.append(pl.col(ow).str.to_uppercase().alias(ow))
        elif ow_mode == "add1":
            ow_exprs.append((pl.col(ow) + 1).alias(ow))
        else:
            ow_exprs.append(pl.lit(p["replacement"]).alias(ow))

    win_exprs = (ow_exprs + wins) if p.get("ow_before", False) else (wins + ow_exprs)

    if method == "select":
        sel = [pl.col("row_id"), pl.col("group"), pl.col("value")]
        if p.get("two_windows_diff_key") or "group2" in (over_cols if isinstance(over_cols, list) else [over_cols]) or p.get("filter_column") == "group2" or p.get("overwrite") == "group2":
            sel.append(pl.col("group2"))
        ow_col = p["overwrite"]
        sel = [s for s in sel if ow_col is None or s.meta.output_name() != ow_col]
        q = df.select(sel + win_exprs)
    elif method == "separate":
        q = df.with_columns(wins).with_columns(ow_exprs)
    else:
        q = df.with_columns(win_exprs)

    c = pl.col(p["filter_column"])
    val = p["filter_value"]
    if filter_op == "eq":
        pred = c == val
    elif filter_op == "ne":
        pred = c != val
    elif filter_op == "is_in":
        pred = c.is_in([val])
    else:
        pred = c.is_null()

    out = q.filter(pred).select(["row_id", "group", "value", "group_stat"]).collect(predicate_pushdown=False)
    return [list(r) for r in out.iter_rows()]
