import random

_WIDTH = {
    "Int16": 16,
    "Int32": 32,
    "Int64": 64,
    "UInt32": 32,
    "UInt64": 64,
    "Float32": 32,
    "Float64": 64,
}

_INT_TYPES = ["Int16", "Int32", "Int64", "UInt32", "UInt64"]
_FLOAT_TYPES = ["Float32", "Float64"]


def _supertype(a, b):
    if a == b:
        return a
    if a.startswith("Float") and b.startswith("Float"):
        return "Float64"
    if a.startswith("Float") or b.startswith("Float"):
        return None
    if a.startswith("Int") and b.startswith("Int"):
        return a if _WIDTH[a] >= _WIDTH[b] else b
    if a.startswith("UInt") and b.startswith("UInt"):
        return a if _WIDTH[a] >= _WIDTH[b] else b
    u = a if a.startswith("UInt") else b
    return "Int128" if u == "UInt64" else "Int64"


def sample(rng: random.Random):
    if rng.random() < 0.25:
        ldtype = rng.choice(_FLOAT_TYPES)
        rdtype = rng.choice(_FLOAT_TYPES)
    else:
        ldtype = rng.choice(_INT_TYPES)
        rdtype = rng.choice(_INT_TYPES)
        if ldtype == "Int16" and rdtype == "Int32":
            rdtype = "Int64"

    nl = rng.randint(1, 5)
    nr = rng.randint(1, 5)
    pool = [1, 2, 3, 4, 5, 6, 7]
    lk = [float(v) if "Float" in ldtype else v for v in (rng.choice(pool) for _ in range(nl))]
    rk = [float(v) if "Float" in rdtype else v for v in (rng.choice(pool) for _ in range(nr))]

    words = ["a", "b", "c", "d", "longer_string_12345", ""]
    ls = [rng.choice(words) for _ in range(nl)]
    rx = [rng.choice(words) for _ in range(nr)]
    ry = [rng.choice(words) for _ in range(nr)]

    return {
        "lk": lk,
        "ls": ls,
        "rk": rk,
        "rx": rx,
        "ry": ry,
        "ldtype": ldtype,
        "rdtype": rdtype,
        "how": rng.choice(["full", "full", "full", "full", "full", "left", "right", "inner"]),
        "coalesce": rng.choice([True, True, True, True, False]),
        "unique": rng.choice([True, True, True, True, False]),
        "engine": rng.choice([None, "streaming", "streaming", "streaming", "in-memory"]),
    }


def applies(p):
    st = _supertype(p["ldtype"], p["rdtype"])
    return (
        p.get("how", "full") == "full"
        and p.get("coalesce", True) is True
        and p["unique"] is True
        and p["engine"] in (None, "streaming")
        and st is not None
        and st != p["ldtype"]
    )


def workaround(p):
    import polars as pl

    dtypes = {
        "Int16": pl.Int16, "Int32": pl.Int32, "Int64": pl.Int64,
        "UInt32": pl.UInt32, "UInt64": pl.UInt64,
        "Float32": pl.Float32, "Float64": pl.Float64,
    }
    left = pl.LazyFrame({
        "k": pl.Series(p["lk"], dtype=dtypes[p["ldtype"]]),
        "s": p["ls"],
    })
    right = pl.LazyFrame({
        "k": pl.Series(p["rk"], dtype=dtypes[p["rdtype"]]),
        "x": p["rx"],
        "y": p["ry"],
    })
    out = left.join(
        right,
        on="k",
        how=p.get("how", "full"),
        coalesce=p.get("coalesce", True),
    )
    if p["unique"]:
        out = out.unique()
    df = out.collect(engine="in-memory")
    return sorted([list(row) for row in df.rows()], key=repr)
