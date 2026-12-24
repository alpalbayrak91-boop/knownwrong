import random


def sample(rng: random.Random):
    is_struct = rng.random() < 0.8
    n = rng.choice([1, 2, 3, 4, 5, 6])
    branch = rng.choice(["then", "otherwise"])
    agg = rng.choice(["first", "last", "none"])
    mask = [rng.choice([True, False, None]) for _ in range(n)]
    if rng.random() < 0.85:
        mask = [rng.choice([True, False]) for _ in range(n)]

    def make_val():
        if is_struct:
            return {
                "foo": None if rng.random() < 0.1 else rng.randint(0, 9),
                "bar": None if rng.random() < 0.1 else rng.choice(["a", "b", "c"]),
            }
        return rng.randint(1, 9)

    if_true = [make_val() for _ in range(n)]
    if_false = [make_val() for _ in range(n)]

    full_has_null = rng.random() < 0.6
    if full_has_null:
        idx = rng.randrange(n)
        if branch == "otherwise" or agg == "none":
            if_true[idx] = None
        else:
            if_false[idx] = None
    if full_has_null and rng.random() < 0.2:
        if branch == "otherwise":
            if_false[0 if agg == "first" else -1] = None
        else:
            if_true[0 if agg == "first" else -1] = None

    return {"mask": mask, "if_true": if_true, "if_false": if_false, "branch": branch, "agg": agg}


def applies(p):
    if p["agg"] == "none" or len(p["mask"]) < 2:
        return False
    sample_val = next((v for v in p["if_false"] + p["if_true"] if v is not None), None)
    if not isinstance(sample_val, dict):
        return False
    full = p["if_true"] if p["branch"] == "otherwise" else p["if_false"]
    return any(v is None for v in full)


def workaround(p):
    import polars as pl

    sample_val = next((v for v in p["if_false"] + p["if_true"] if v is not None), None)
    is_struct = isinstance(sample_val, dict)
    value_dtype = pl.Struct({"foo": pl.Int32, "bar": pl.String}) if is_struct else pl.Int64
    df = pl.DataFrame(
        {"mask": p["mask"], "if_true": p["if_true"], "if_false": p["if_false"]},
        schema={"mask": pl.Boolean, "if_true": value_dtype, "if_false": value_dtype},
    )
    if p["agg"] == "none":
        th, oth = pl.col("if_true"), pl.col("if_false")
    elif p["branch"] == "otherwise":
        th = pl.col("if_true")
        base = pl.col("if_false").first() if p["agg"] == "first" else pl.col("if_false").last()
        oth = pl.repeat(base, pl.len())
    else:
        base = pl.col("if_true").first() if p["agg"] == "first" else pl.col("if_true").last()
        th = pl.repeat(base, pl.len())
        oth = pl.col("if_false")
    values = df.select(pl.when(pl.col("mask")).then(th).otherwise(oth).alias("out"))["out"].to_list()
    if is_struct:
        return [None if v is None else [v["foo"], v["bar"]] for v in values]
    return [None if v is None else int(v) for v in values]
