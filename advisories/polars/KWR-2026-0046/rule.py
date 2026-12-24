"""Condition and workaround for KWR-2026-0046."""


def sample(rng):
    n = rng.choice([0, 1, 2, 3, 4, 5, 6])
    pool = ["apple", "banana", "cherry", "date", "fig", "grape", "pear"]
    values = [rng.choice(pool) for _ in range(n)]
    if n >= 2 and rng.random() < 0.25:
        values.sort()
    k = rng.choice([0, 1, 2, 3, max(1, n)])
    which = rng.choice(["top_k", "bottom_k"])
    dtype = rng.choice(["Categorical", "Categorical", "String"])
    return {"values": values, "k": k, "which": which, "dtype": dtype}


def applies(p):
    if p.get("dtype", "Categorical") != "Categorical":
        return False
    k = p["k"]
    vals = [v for v in p["values"] if v is not None]
    if k <= 0 or k >= len(vals):
        return False
    codes = {}
    for v in vals:
        if v not in codes:
            codes[v] = len(codes)
    lex = sorted(vals)
    if p["which"] == "top_k":
        want = sorted(lex[-k:])
        phys = sorted(sorted(vals, key=lambda v: codes[v], reverse=True)[:k])
    else:
        want = sorted(lex[:k])
        phys = sorted(sorted(vals, key=lambda v: codes[v])[:k])
    return phys != want


def workaround(p):
    import polars as pl
    dtype = pl.String if p.get("dtype") == "String" else pl.Categorical
    s = pl.Series("c", p["values"], dtype=dtype)
    if dtype == pl.Categorical:
        s = s.cast(pl.String)
    return getattr(s, p["which"])(p["k"]).to_list()
