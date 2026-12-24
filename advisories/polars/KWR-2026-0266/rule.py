import random


def sample(rng: random.Random):
    source = rng.choice(["value_counts", "struct_expr", "literal"])
    kind = rng.choice(["int", "float", "str"])
    n = rng.randint(1, 8)
    with_null = rng.random() < 0.55

    if kind == "int":
        pool = [-3, -1, 0, 1, 2, 3, 5]
    elif kind == "float":
        pool = [-2.5, 0.0, 1.5, 2.5, 4.0]
    else:
        pool = ["x", "y", "z", ""]

    values = [None if (with_null and rng.random() < 0.35) else rng.choice(pool) for _ in range(n)]

    if source == "value_counts":
        struct = rng.choice(["a", "a", "stats"])
        filter_col = "a"
    else:
        struct = rng.choice(["a", "b", "stats"])
        filter_col = rng.choice(["a", "b"])

    pred = rng.choice(["is_null", "is_not_null", "eq", "ne"])
    if pred in ("is_null", "is_not_null"):
        target = None
    elif filter_col == "b" and source != "value_counts":
        target = rng.choice([10 * (i + 1) for i in range(n)] + [999])
    else:
        non_null = [v for v in values if v is not None]
        if non_null and rng.random() < 0.7:
            target = rng.choice(non_null)
        else:
            target = {"int": 99, "float": 99.5, "str": "absent"}[kind]

    pushdown = rng.random() < 0.8
    return {
        "source": source,
        "values": values,
        "struct": struct,
        "filter_col": filter_col,
        "pred": pred,
        "target": target,
        "pushdown": pushdown,
    }


def applies(p):
    if not p["pushdown"] or p["struct"] != p["filter_col"]:
        return False
    if p["source"] == "value_counts" and p["filter_col"] != "a":
        return False
    col_vals = p["values"] if p["filter_col"] == "a" else [10 * (i + 1) for i in range(len(p["values"]))]
    pred = p["pred"]
    if pred in ("is_null", "is_not_null"):
        return any(v is None for v in col_vals)
    if pred == "eq":
        return p["target"] in col_vals
    return p["target"] in col_vals or (not isinstance(p["target"], str) and any(v is None for v in col_vals))


def workaround(p):
    import polars as pl

    src = p["source"]
    sname = p["struct"]
    safe_name = "__unnest_tmp"
    if src == "value_counts":
        lf = pl.DataFrame({"a": p["values"]}).lazy().select(pl.col("a").value_counts().alias(safe_name)).unnest(safe_name)
    elif src == "struct_expr":
        b_vals = [10 * (i + 1) for i in range(len(p["values"]))]
        lf = pl.DataFrame({"a": p["values"], "b": b_vals}).lazy().select(pl.struct(["a", "b"]).alias(safe_name)).unnest(safe_name)
    else:
        b_vals = [10 * (i + 1) for i in range(len(p["values"]))]
        rows = [{"a": v, "b": b} for v, b in zip(p["values"], b_vals)]
        lf = pl.DataFrame({sname: rows}).lazy().rename({sname: safe_name}).unnest(safe_name)

    col = pl.col(p["filter_col"])
    pred = p["pred"]
    if pred == "is_null":
        expr = col.is_null()
    elif pred == "is_not_null":
        expr = col.is_not_null()
    elif pred == "eq":
        expr = col == p["target"]
    else:
        expr = col != p["target"]

    out = lf.filter(expr).collect(predicate_pushdown=p["pushdown"])
    rows = [(r[0], int(r[1])) for r in out.rows()]
    return sorted(rows, key=lambda r: (r[0] is None, str(r[0]), r[1]))
