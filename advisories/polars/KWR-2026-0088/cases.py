"""polars: predicate pushdown pushes fill_null() filters past left, outer, and asof joins,
dropping rows before the join so the join re-adds them with null (issue #10058, PR #10071)."""


def cases():
    return [
        ("left join, fill_null(True), one False flag, one unmatched", True,
         {"ids": [0, 1, 2], "keys": [0, 1], "flags": [True, False], "how": "left", "pred": "fill_true"}),
        ("left join, fill_null(True), no unmatched keys", True,
         {"ids": [0, 1], "keys": [0, 1], "flags": [True, False], "how": "left", "pred": "fill_true"}),
        ("outer join, fill_null(True), one False flag", True,
         {"ids": [0, 1, 2], "keys": [0, 1], "flags": [True, False], "how": "outer", "pred": "fill_true"}),
        ("left join, ~fill_null(False), one True flag", True,
         {"ids": [0, 1, 2], "keys": [0, 1], "flags": [True, False], "how": "left", "pred": "not_fill_false"}),
        ("left join, int fill_null(1) != 2", True,
         {"ids": [0, 1, 2], "keys": [0, 1], "flags": [1, 2], "how": "left", "pred": "int_ne_2"}),
        ("asof join, fill_null(True), one False flag", True,
         {"ids": [0, 1, 2], "keys": [1, 2], "flags": [True, False], "how": "asof", "pred": "fill_true"}),
        ("left join, fill_null(True), all matched True", False,
         {"ids": [0, 1, 2], "keys": [0, 1], "flags": [True, True], "how": "left", "pred": "fill_true"}),
        ("left join, fill_null(False), one False flag", False,
         {"ids": [0, 1, 2], "keys": [0, 1], "flags": [True, False], "how": "left", "pred": "fill_false"}),
        ("inner join, fill_null(True), one False flag", False,
         {"ids": [0, 1, 2], "keys": [0, 1], "flags": [True, False], "how": "inner", "pred": "fill_true"}),
        ("left join, fill_null(1) == 1 (blocked comparison)", False,
         {"ids": [0, 1, 2], "keys": [0, 1], "flags": [1, 2], "how": "left", "pred": "int_eq_1"}),
    ]


def _make_pred(pred_kind):
    import polars as pl

    c = pl.col("flag")
    if pred_kind == "fill_true":
        return c.fill_null(True)
    if pred_kind == "fill_false":
        return c.fill_null(False)
    if pred_kind == "not_fill_false":
        return ~c.fill_null(False)
    if pred_kind == "int_ne_2":
        return c.fill_null(1) != 2
    if pred_kind == "int_eq_1":
        return c.fill_null(1) == 1
    raise ValueError(pred_kind)


def observed(p):
    import polars as pl

    how = p.get("how", "left")
    pred_kind = p.get("pred", "fill_true" if p.get("fill", True) else "fill_false")
    ids = pl.LazyFrame({"id": p["ids"]})
    filters = pl.LazyFrame({"id": p["keys"], "flag": p["flags"]})

    if how == "asof":
        joined = ids.set_sorted("id").join_asof(filters.set_sorted("id"), on="id")
    else:
        joined = ids.join(filters, how=how, on="id")
    out = joined.filter(_make_pred(pred_kind)).collect().sort("id")
    return {"id": out["id"].to_list(), "flag": out["flag"].to_list()}


def _keep(flag, pred_kind):
    if pred_kind == "fill_true":
        return True if flag is None else bool(flag)
    if pred_kind == "fill_false":
        return False if flag is None else bool(flag)
    if pred_kind == "not_fill_false":
        return True if flag is None else (not bool(flag))
    if pred_kind == "int_ne_2":
        return (1 if flag is None else flag) != 2
    if pred_kind == "int_eq_1":
        return (1 if flag is None else flag) == 1
    raise ValueError(pred_kind)


def expected(p):
    how = p.get("how", "left")
    pred_kind = p.get("pred", "fill_true" if p.get("fill", True) else "fill_false")
    ids = p["ids"]
    keys = p["keys"]
    flags = p["flags"]

    right_map = dict(zip(keys, flags))
    rows = []
    if how == "left":
        for i in ids:
            rows.append((i, right_map.get(i)))
    elif how == "inner":
        for i in ids:
            if i in right_map:
                rows.append((i, right_map[i]))
    elif how == "outer":
        all_keys = sorted(set(ids) | set(keys))
        for i in all_keys:
            rows.append((i, right_map.get(i)))
    elif how == "asof":
        sorted_right = sorted(zip(keys, flags))
        for i in ids:
            matched = None
            for k, v in sorted_right:
                if k <= i:
                    matched = v
            rows.append((i, matched))
    else:
        raise ValueError(how)

    kept = [(i, f) for i, f in rows if _keep(f, pred_kind)]
    kept.sort(key=lambda r: r[0])
    return {"id": [r[0] for r in kept], "flag": [r[1] for r in kept]}
