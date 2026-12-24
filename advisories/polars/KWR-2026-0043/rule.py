"""Condition and workaround for KWR-2026-0043."""


def sample(rng):
    n_rows = rng.choice([0, 1, 2, 3, 4, 5, 6])
    n_cols = rng.choice([1, 2, 3])
    names = ["a", "b", "c"][:n_cols]
    cols = {c: [rng.randint(0, 9) for _ in range(n_rows)] for c in names}
    n_exprs = rng.randint(1, n_cols)
    exprs = names[:n_exprs]
    streaming = rng.choice([True, False])
    return {"cols": cols, "exprs": exprs, "streaming": streaming}


def applies(p):
    if not p["streaming"]:
        return False
    exprs = p["exprs"]
    if len(exprs) < 2:
        return False
    cols = p["cols"]
    n_rows = len(cols[exprs[0]])
    if n_rows < 2:
        return False
    all_vals = []
    for c in exprs:
        all_vals.extend(cols[c])
    return len(set(all_vals)) > 1


def workaround(p):
    import polars as pl
    lf = pl.LazyFrame(p["cols"])
    exprs = [pl.col(c) for c in p["exprs"]]
    out = lf.select(pl.concat(exprs)).collect(engine="in-memory")
    return out.to_series().to_list()
