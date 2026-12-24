import random

METHODS = ("set_intersection", "set_union", "set_difference", "set_symmetric_difference")


def sample(rng: random.Random):
    method = rng.choice(METHODS)
    mode = rng.choice(["select", "with_columns"])
    dtype = rng.choice(["int", "str"])
    n_rows = rng.choice([1, 2, 3])
    n_cols = rng.choice([1, 2, 3])
    pool = [1, 2, 3, 4, 5, 6] if dtype == "int" else ["a", "b", "c", "d", "e"]

    def rand_list():
        return rng.sample(pool, rng.randint(0, 3))

    data = {name: [rand_list() for _ in range(n_rows)] for name in ("x", "y", "z")}
    cols = rng.sample(["x", "y", "z"], n_cols)
    if rng.random() < 0.5:
        data["w"] = [rand_list() for _ in range(n_rows)]
        other = "w"
    else:
        other = rand_list()
    return dict(data, cols=cols, other=other, mode=mode, method=method, dtype=dtype)


def applies(p):
    return len(p["cols"]) >= 2


def workaround(p):
    import polars as pl
    data = {k: v for k, v in p.items() if k not in ("cols", "other", "mode", "method", "dtype")}
    inner = pl.String if p.get("dtype") == "str" else pl.Int64
    schema = {k: pl.List(inner) for k in data}
    df = pl.DataFrame(data, schema=schema)
    exprs = [getattr(pl.col(c).list, p["method"])(p["other"]) for c in p["cols"]]
    out = df.select(*exprs) if p["mode"] == "select" else df.with_columns(*exprs)
    return {name: out[name].to_list() for name in out.columns if name in p["cols"]}
