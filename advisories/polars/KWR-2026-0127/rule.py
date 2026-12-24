"""Condition and workaround for KWR-2026-0127."""


def sample(rng):
    n = rng.choice([0, 1, 2, 3, 4, 5, 8])
    values = [None if rng.random() < 0.15 else rng.randint(-10, 10) for _ in range(n)]
    offset = rng.randint(-12, 5)
    length = rng.choice([None, None, None, 0, 1, 2, 3, 10])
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
