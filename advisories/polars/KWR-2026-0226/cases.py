"""pl.when(cond).then(None).otherwise(struct_col) inverts validity on null-free multi-row structs."""


def cases():
    s2 = [{"x": 1, "y": 2}, {"x": 3, "y": 4}]
    s3 = [{"x": 1, "y": 2}, {"x": 3, "y": 4}, {"x": 5, "y": 6}]
    return [
        ("two rows, all-false predicate, then(None).otherwise(struct)", True,
         {"cond": [False, False], "s": s2, "then_null": True, "swap": False, "struct": True}),
        ("two rows, mixed predicate, then(None).otherwise(struct)", True,
         {"cond": [True, False], "s": s2, "then_null": True, "swap": False, "struct": True}),
        ("three rows, predicate with null, then(None).otherwise(struct)", True,
         {"cond": [True, False, None], "s": s3, "then_null": True, "swap": False, "struct": True}),
        ("two rows, all-true predicate, then(None).otherwise(struct)", True,
         {"cond": [True, True], "s": s2, "then_null": True, "swap": False, "struct": True}),
        ("single row, then(None).otherwise(struct)", False,
         {"cond": [False], "s": [{"x": 1, "y": 2}], "then_null": True, "swap": False, "struct": True}),
        ("two rows, struct column already has a null", False,
         {"cond": [True, False], "s": [{"x": 1, "y": 2}, None], "then_null": True, "swap": False, "struct": True}),
        ("two rows, swapped then(struct).otherwise(None)", False,
         {"cond": [True, False], "s": s2, "then_null": True, "swap": True, "struct": True}),
        ("two rows, non-struct integer column", False,
         {"cond": [False, False], "s": [10, 20], "then_null": True, "swap": False, "struct": False}),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({
        "cond": pl.Series("cond", p["cond"], dtype=pl.Boolean),
        "s": p["s"],
    })
    if p["swap"]:
        expr = pl.when(pl.col("cond")).then(pl.col("s")).otherwise(None)
    else:
        then_val = None if p["then_null"] else pl.col("s")
        expr = pl.when(pl.col("cond")).then(then_val).otherwise(pl.col("s"))
    out = df.select(expr.alias("out"))["out"]
    return {
        "is_null": out.is_null().to_list(),
        "values": out.to_list(),
    }


def expected(p):
    values = []
    for c, v in zip(p["cond"], p["s"]):
        cond_true = c is True
        if p["swap"]:
            values.append(v if cond_true else None)
        else:
            if cond_true:
                values.append(None if p["then_null"] else v)
            else:
                values.append(v)
    return {
        "is_null": [v is None for v in values],
        "values": values,
    }
