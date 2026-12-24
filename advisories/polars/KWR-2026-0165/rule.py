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

_PAIRS = [
    ("Int32", "Int64"),
    ("Int16", "Int64"),
    ("UInt32", "UInt64"),
    ("Float32", "Float64"),
    ("Int64", "Int32"),
    ("Int32", "Int32"),
    ("Int64", "Int64"),
    ("Float64", "Float64"),
]


def sample(rng: random.Random):
    ldtype, rdtype = rng.choice(_PAIRS)
    is_float = ldtype.startswith("Float") or rdtype.startswith("Float")
    ln = rng.randint(1, 4)
    rn = rng.randint(1, 3)
    lk = [rng.randint(1, 9) for _ in range(ln)]
    rk = [rng.randint(1, 9) for _ in range(rn)]
    if is_float:
        lk = [float(x) for x in lk]
        rk = [float(x) for x in rk]
    ls = [rng.choice(["a", "b", "c", "d"]) for _ in range(ln)]
    rx = [rng.choice(["e", "f", "g"]) for _ in range(rn)]
    ry = [rng.choice(["h", "i", "j"]) for _ in range(rn)]
    return {
        "lk": lk,
        "ls": ls,
        "rk": rk,
        "rx": rx,
        "ry": ry,
        "ldtype": ldtype,
        "rdtype": rdtype,
        "how": rng.choice(["full", "full", "full", "full", "inner", "left", "right"]),
        "coalesce": rng.choice([True, True, True, True, False]),
        "unique": rng.choice([True, True, True, True, False]),
        "engine": rng.choice([None, "streaming", "streaming", "in-memory"]),
    }


def applies(p):
    return (
        p.get("how", "full") == "full"
        and p.get("coalesce", True) is True
        and p["unique"] is True
        and p["engine"] in (None, "streaming")
        and _WIDTH[p["ldtype"]] < _WIDTH[p["rdtype"]]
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
