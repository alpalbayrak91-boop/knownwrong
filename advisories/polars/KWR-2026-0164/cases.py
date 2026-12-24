"""Polars pushes a filter on an overwritten common window partition column below with_columns/select."""


def cases():
    original = {
        "group": ["a", "a", "b", "b"],
        "value": [10, 1, 100, -20],
        "row_id": [0, 1, 2, 3],
    }
    return [
        ("with_columns overwrites partition key, filter for new value", True,
         dict(original, method="with_columns", win_fn="sum", overwrite="group",
              replacement="x", filter_column="group", filter_op="eq", filter_value="x")),
        ("select overwrites partition key, filter for new value", True,
         dict(original, method="select", win_fn="sum", overwrite="group",
              replacement="x", filter_column="group", filter_op="eq", filter_value="x")),
        ("with_columns overwrites partition key with different groups, filter for old key", True,
         {"group": ["u", "v", "u", "v", "v"],
          "value": [2, 3, 5, 7, 11],
          "row_id": [0, 1, 2, 3, 4],
          "method": "with_columns", "win_fn": "mean", "overwrite": "group",
          "replacement": "y", "filter_column": "group", "filter_op": "eq", "filter_value": "u"}),
        ("window and overwrite in separate with_columns calls", False,
         dict(original, method="separate", win_fn="sum", overwrite="group",
              replacement="x", filter_column="group", filter_op="eq", filter_value="x")),
        ("two windows with different partition columns", False,
         {"group": ["a", "a", "b", "b"], "group2": ["p", "q", "p", "q"],
          "value": [10, 1, 100, -20], "row_id": [0, 1, 2, 3],
          "method": "with_columns", "win_fn": "sum", "two_windows_diff_key": True,
          "overwrite": "group", "replacement": "x", "filter_column": "group",
          "filter_op": "eq", "filter_value": "x"}),
        ("value column overwritten instead of partition key", False,
         dict(original, method="with_columns", win_fn="sum", overwrite="value",
              replacement=999, filter_column="value", filter_op="eq", filter_value=999)),
    ]


def _win_expr(win_fn, over_cols):
    import polars as pl

    col = pl.col("value")
    if win_fn == "sum":
        e = col.sum()
    elif win_fn == "mean":
        e = col.mean()
    elif win_fn == "count":
        e = col.count()
    elif win_fn == "cum_sum":
        e = col.cum_sum()
    else:
        raise ValueError(win_fn)
    return e.over(over_cols).alias("group_stat")


def _filter_expr(col_name, op, val):
    import polars as pl

    c = pl.col(col_name)
    if op == "eq":
        return c == val
    if op == "ne":
        return c != val
    if op == "is_in":
        return c.is_in([val])
    if op == "is_null":
        return c.is_null()
    raise ValueError(op)


def _apply_overwrite(exprs, overwrite, replacement, ow_mode):
    import polars as pl

    if overwrite is None:
        return exprs
    if ow_mode == "upper":
        exprs.append(pl.col(overwrite).str.to_uppercase().alias(overwrite))
    elif ow_mode == "add1":
        exprs.append((pl.col(overwrite) + 1).alias(overwrite))
    else:
        exprs.append(pl.lit(replacement).alias(overwrite))
    return exprs


def observed(p):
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

    w1 = _win_expr(win_fn, over_cols)
    wins = [w1]
    if p.get("two_windows_diff_key"):
        wins.append(pl.col("value").sum().over("group2").alias("group_stat2"))
    if p.get("ow_before", False):
        win_exprs = _apply_overwrite([], p["overwrite"], p["replacement"], ow_mode) + wins
    else:
        win_exprs = list(wins)
        _apply_overwrite(win_exprs, p["overwrite"], p["replacement"], ow_mode)

    if method == "select":
        sel = [pl.col("row_id"), pl.col("group"), pl.col("value")]
        if p.get("two_windows_diff_key") or "group2" in (over_cols if isinstance(over_cols, list) else [over_cols]) or p.get("filter_column") == "group2" or p.get("overwrite") == "group2":
            sel.append(pl.col("group2"))
        ow_col = p["overwrite"]
        sel = [s for s in sel if ow_col is None or s.meta.output_name() != ow_col]
        q = df.select(sel + win_exprs)
    elif method == "separate":
        ow_expr = _apply_overwrite([], p["overwrite"], p["replacement"], ow_mode)
        q = df.with_columns(wins).with_columns(ow_expr)
    else:
        q = df.with_columns(win_exprs)

    pred = _filter_expr(p["filter_column"], filter_op, p["filter_value"])
    out = q.filter(pred).select(["row_id", "group", "value", "group_stat"]).collect()
    return [list(r) for r in out.iter_rows()]


def _group_stat(values, win_fn):
    if win_fn == "sum":
        s = sum(values)
        return [s] * len(values)
    if win_fn == "mean":
        m = sum(values) / len(values)
        return [m] * len(values)
    if win_fn == "count":
        c = len(values)
        return [c] * len(values)
    if win_fn == "cum_sum":
        acc, out = 0, []
        for v in values:
            acc += v
            out.append(acc)
        return out
    raise ValueError(win_fn)


def expected(p):
    # Window statistics are computed on the input columns. Any overwrite in the same
    # with_columns/select takes effect for the subsequent filter.
    groups = p["group"]
    group2 = p.get("group2")
    values = p["value"]
    row_ids = p["row_id"]
    win_fn = p.get("win_fn", "sum")
    ow_mode = p.get("ow_mode", "lit")
    over_cols = p.get("over_cols", "group")
    filter_op = p.get("filter_op", "eq")

    buckets = {}
    for i in range(len(row_ids)):
        if isinstance(over_cols, list):
            key = tuple((group2[i] if c == "group2" else groups[i]) for c in over_cols)
        else:
            key = groups[i]
        buckets.setdefault(key, []).append(i)

    stats = [None] * len(row_ids)
    for idxs in buckets.values():
        gvals = [values[i] for i in idxs]
        res = _group_stat(gvals, win_fn)
        for i, r in zip(idxs, res):
            stats[i] = r

    def new_val(col, old):
        if p["overwrite"] != col:
            return old
        if ow_mode == "upper":
            return None if old is None else old.upper()
        if ow_mode == "add1":
            return None if old is None else old + 1
        return p["replacement"]

    rows = []
    for i in range(len(row_ids)):
        fg = new_val("group", groups[i])
        fv = new_val("value", values[i])
        fg2 = new_val("group2", group2[i]) if group2 is not None else None
        out_map = {"row_id": row_ids[i], "group": fg, "value": fv, "group2": fg2}
        val = out_map[p["filter_column"]]
        if filter_op == "eq":
            keep = val is not None and val == p["filter_value"]
        elif filter_op == "ne":
            keep = val is not None and val != p["filter_value"]
        elif filter_op == "is_in":
            keep = val is not None and val == p["filter_value"]
        elif filter_op == "is_null":
            keep = val is None
        else:
            raise ValueError(filter_op)
        if keep:
            rows.append([row_ids[i], fg, fv, stats[i]])
    return rows
