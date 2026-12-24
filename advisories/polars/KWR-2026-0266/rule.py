import random


def sample(rng: random.Random):
    source = rng.choice(["value_counts", "struct_expr", "literal"])
    use_str = rng.random() < 0.3
    pool = ["x", "y", "z"] if use_str else [1, 2, 3, 4]
    n = rng.randint(1, 5)
    vals = [rng.choice(pool) for _ in range(n)]
    if rng.random() < 0.55:
        vals[rng.randrange(len(vals))] = None
    struct = rng.choice(["a", "a", "stats"])
    if source == "value_counts":
        filter_col = "a"
    else:
        filter_col = rng.choice(["a", "a", "b"])
    pred = rng.choice(["is_null", "is_not_null", "eq", "ne"])
    if pred in ("eq", "ne"):
        target = 10 if filter_col == "b" else rng.choice(pool)
    else:
        target = None
    pushdown = rng.random() < 0.8
    return {
        "source": source,
        "values": vals,
        "struct": struct,
        "filter_col": filter_col,
        "pred": pred,
        "target": target,
        "pushdown": pushdown,
    }


def applies(p):
    if not p["pushdown"] or p["struct"] != "a" or p["filter_col"] != "a":
        return False
    pred = p["pred"]
    if pred in ("is_null", "is_not_null"):
        return any(v is None for v in p["values"])
    return p["target"] in p["values"] or (pred == "ne" and any(v is None for v in p["values"]))


def workaround(p):
    import polars as pl

    src = p["source"]
    sname = p["struct"]
    if src == "value_counts":
        c = pl.col("a").value_counts()
        if sname != "a":
            c = c.alias(sname)
        lf = pl.DataFrame({"a": p["values"]}).lazy().select(c).unnest(sname)
    elif src == "struct_expr":
        b_vals = [10 * (i + 1) for i in range(len(p["values"]))]
        lf = pl.DataFrame({"a": p["values"], "b": b_vals}).lazy().select(pl.struct(["a", "b"]).alias(sname)).unnest(sname)
    else:
        b_vals = [10 * (i + 1) for i in range(len(p["values"]))]
        rows = [{"a": v, "b": b} for v, b in zip(p["values"], b_vals)]
        lf = pl.DataFrame({sname: rows}).lazy().unnest(sname)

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

    out = lf.filter(expr).collect(predicate_pushdown=False)
    rows = [(r[0], int(r[1])) for r in out.rows()]
    return sorted(rows, key=lambda r: (r[0] is None, str(r[0]), r[1]))
