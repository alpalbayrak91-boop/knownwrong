"""Condition and workaround for KWR-2026-0127."""


def sample(rng):
    n = rng.choice([0, 1, 2, 3, 4, 5, 8, 15])
    values = [None if rng.random() < 0.2 else rng.randint(-100, 100) for _ in range(n)]
    offset = rng.choice([
        -n - 10, -n - 2, -n - 1, -n, -max(1, n - 1), -1, 0, 1, max(1, n - 1), n, n + 2,
    ])
    length = rng.choice([None, None, None, None, 0, 1, 2, n, n + 3])
    return {"values": values, "offset": offset, "length": length}


def applies(p):
    n = len(p["values"])
    return n > 0 and p.get("length") is None and p["offset"] < -n


def workaround(p):
    import polars as pl
    s = pl.Series("a", p["values"], dtype=pl.Int64)
    offset = p["offset"]
    length = p.get("length")
    if length is None:
        return s.slice(max(offset, -len(s))).to_list()
    return s.slice(offset, length).to_list()
