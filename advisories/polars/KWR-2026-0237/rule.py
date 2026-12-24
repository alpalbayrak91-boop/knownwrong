"""Condition and workaround rule for KWR-2026-0237."""


def _make_values(p):
    n = p["n"]
    n_long = p.get("n_long", 0)
    n_short = n - n_long
    vals = [f"v{i}" for i in range(n_short)] + [
        f"long_string_value_{i:03d}" for i in range(n_long)
    ]
    if p.get("has_null"):
        vals = [None] + vals
    return vals


def sample(rng):
    # Polars writes PLAIN pages when all values are unique and n > 128;
    # dictionary-encodes when n <= 128.
    n = rng.choice([50, 128, 129, 130, 140, 160])
    n_long = rng.choice([0, 10, 20])
    n_short = n - n_long
    short_pool = [f"v{i}" for i in range(n_short)]
    long_pool = [f"long_string_value_{i:03d}" for i in range(n_long)]
    absent_short = ["zzz1", "zzz2", "zzz3", "zzz4"]
    absent_long = ["absent_long_value_999"]

    kind = rng.choice([
        "short_only", "short_only", "short_then_long",
        "long_then_short", "long_only", "mixed",
    ])
    if kind == "short_only":
        k = rng.randint(1, 7)
        pool = short_pool + absent_short
        targets = [rng.choice(pool) for _ in range(k)]
    elif kind == "short_then_long":
        k_s = rng.randint(1, 5)
        k_l = rng.randint(1, 3)
        targets = (
            [rng.choice(short_pool + absent_short) for _ in range(k_s)]
            + [rng.choice(long_pool + absent_long) for _ in range(k_l)]
        )
    elif kind == "long_then_short":
        k_s = rng.randint(1, 5)
        targets = (
            [rng.choice(long_pool + absent_long)]
            + [rng.choice(short_pool) for _ in range(k_s)]
        )
    elif kind == "long_only":
        k = rng.randint(1, 6)
        targets = [rng.choice(long_pool + absent_long) for _ in range(k)]
    else:
        k = rng.randint(1, 7)
        pool = short_pool + long_pool + absent_short + absent_long
        targets = [rng.choice(pool) for _ in range(k)]

    return {
        "n": n,
        "n_long": n_long,
        "targets": targets,
        "binary": rng.choice([False, False, True]),
        "has_null": rng.choice([False, False, False, True]),
        "pushdown": rng.choice([True, True, False]),
    }


def applies(p):
    if not p["pushdown"]:
        return False
    if p["has_null"]:
        return False
    # Native Polars write_parquet uses PLAIN encoding on unique columns with n > 128.
    if p["n"] <= 128:
        return False
    # Count leading short (<=12B) targets before the first spill (either >12B or 5th target).
    leading_short = []
    spilled = False
    for t in p["targets"]:
        if len(t.encode()) <= 12 and len(leading_short) < 4:
            leading_short.append(t)
        else:
            spilled = True
            break
    return spilled and len(leading_short) > 0


def workaround(p):
    import os
    import tempfile
    import polars as pl

    vals = _make_values(p)
    targets = list(p["targets"])
    if p["binary"]:
        vals = [v.encode() if v is not None else None for v in vals]
        targets = [t.encode() for t in targets]

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "data.parquet")
        pl.DataFrame({"id": vals}).write_parquet(path)
        out = pl.scan_parquet(path).filter(pl.col("id").is_in(targets)).collect(
            predicate_pushdown=False
        )
        res = out["id"].to_list()
        if p["binary"]:
            res = [v.decode() if isinstance(v, bytes) else v for v in res]
        return sorted(res)
