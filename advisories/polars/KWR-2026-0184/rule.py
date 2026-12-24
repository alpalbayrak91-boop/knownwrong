import random


def sample(rng: random.Random):
    api = rng.choice(["Series", "Expr"])
    dtype = rng.choice(["i64", "str"])
    empty_as_null = rng.choice([False, False, True])
    keep_nulls = rng.choice([True, True, False])
    n_rows = rng.randint(2, 4)

    def make_elem():
        if dtype == "str":
            return rng.choice(["a", "b", "c", "d"])
        return rng.randint(-9, 9)

    def make_inner():
        r = rng.random()
        if r < 0.15:
            return None
        if r < 0.45:
            return []
        return [make_elem() for _ in range(rng.randint(1, 2))]

    rows = [[make_inner() for _ in range(rng.randint(1, 2))] for _ in range(n_rows)]
    return {
        "rows": rows,
        "api": api,
        "dtype": dtype,
        "empty_as_null": empty_as_null,
        "keep_nulls": keep_nulls,
    }


def _exploded_len(row, empty_as_null, keep_nulls):
    total = 0
    for inner in row:
        if inner is None:
            if keep_nulls:
                total += 1
        elif len(inner) == 0:
            if empty_as_null:
                total += 1
        else:
            total += len(inner)
    return total


def applies(p):
    inner_counts = [len(row) for row in p["rows"]]
    exp_counts = [_exploded_len(row, p["empty_as_null"], p["keep_nulls"]) for row in p["rows"]]
    return sum(exp_counts) == sum(inner_counts) and any(a != b for a, b in zip(inner_counts, exp_counts))


def workaround(p):
    import polars as pl

    inner = pl.String if p["dtype"] == "str" else pl.Int64
    s = pl.Series("a", p["rows"], dtype=pl.List(pl.List(inner)))
    expr = pl.element().explode(empty_as_null=p["empty_as_null"], keep_nulls=p["keep_nulls"])
    if p["api"] == "Expr":
        return pl.DataFrame({"a": s}).select(pl.col("a").list.eval(expr))["a"].to_list()
    return s.list.eval(expr).to_list()
