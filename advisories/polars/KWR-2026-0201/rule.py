import random

METHODS = ("set_intersection", "set_union", "set_difference", "set_symmetric_difference")


def sample(rng: random.Random):
    method = rng.choice(METHODS)
    mode = rng.choice(["select", "with_columns"])
    dtype = rng.choice(["int", "str"])
    use_col_other = rng.random() < 0.6
    # On 0 rows, Polars broadcasts a literal argument to length 1 (even on fixed releases),
    # so only sample 0 rows when `other` is a column name.
    n_rows = rng.choice([0, 1, 2, 3, 4]) if use_col_other else rng.choice([1, 2, 3, 4])
    n_cols = rng.choice([1, 2, 3])
    pool = [1, 2, 3, 4, 5, 6] if dtype == "int" else ["a", "b", "c", "d", "e"]

    def rand_list():
        if rng.random() < 0.1:
            return None
        k = rng.randint(0, 3)
        return [rng.choice(pool) for _ in range(k)]

    data = {name: [rand_list() for _ in range(n_rows)] for name in ("x", "y", "z")}
    cols = rng.sample(["x", "y", "z"], n_cols)
    if use_col_other:
        data["w"] = [rand_list() for _ in range(n_rows)]
        other = rng.choice(["w", "w", cols[0]])
    else:
        other = [rng.choice(pool) for _ in range(rng.randint(0, 3))]
    return dict(data, cols=cols, other=other, mode=mode, method=method, dtype=dtype)


def applies(p):
    if len(p["cols"]) < 2:
        return False
    first_col = p["cols"][0]
    n_rows = len(p[first_col])
    if p["mode"] == "with_columns" and n_rows == 0:
        return False
    return True


def workaround(p):
    import polars as pl
    data = {k: v for k, v in p.items() if k not in ("cols", "other", "mode", "method", "dtype")}
    inner = pl.String if p.get("dtype") == "str" else pl.Int64
    schema = {k: pl.List(inner) for k in data}
    df = pl.DataFrame(data, schema=schema)
    exprs = [getattr(pl.col(c).list, p["method"])(p["other"]) for c in p["cols"]]
    out = df.select(*exprs) if p["mode"] == "select" else df.with_columns(*exprs)
    return {name: out[name].to_list() for name in out.columns if name in p["cols"]}
