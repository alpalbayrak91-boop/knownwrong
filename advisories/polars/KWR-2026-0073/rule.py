import random


def sample(rng: random.Random):
    suffix = rng.choice(["_right", "_r"])
    how = rng.choice(["inner", "left", "full"])
    coalesce = True if how == "full" else None
    engine = rng.choice(["in-memory", "streaming"])
    op = rng.choice(["collect", "select", "filter", "select_unused"])
    # Avoid the known Rust panic in 2.1.0 for full(coalesce=True) + filter(suffixed).
    if how == "full" and op == "filter":
        op = rng.choice(["collect", "select"])

    collides = rng.random() < 0.55
    rk = "id" + suffix if collides else "key"
    lk = "id"
    left = {
        "id": [1, 2, 3],
        "name": rng.sample(["ann", "bob", "cy", "dan", "eve"], 3),
    }
    right_vals = rng.sample([10, 20, 30, 40, 50], 3)
    target_val = right_vals[0]
    right = {
        "id": right_vals,
        rk: [1, 2, 9],
        "score": [rng.randint(1, 9) for _ in range(3)],
    }
    target = "name" if op == "select_unused" else "id" + suffix
    return {
        "left": left,
        "right": right,
        "left_on": lk,
        "right_on": rk,
        "how": how,
        "suffix": suffix,
        "coalesce": coalesce,
        "engine": engine,
        "target": target,
        "value": target_val,
        "op": op,
    }


def applies(p):
    if p["op"] == "select_unused":
        return False
    lk, rk = p["left_on"], p["right_on"]
    if lk == rk:
        return False
    suffix = p.get("suffix", "_right")
    if p.get("how") == "full" and not p.get("coalesce"):
        return False
    right_non_keys = [c for c in p["right"] if c != rk]
    return any(c in p["left"] and c + suffix == rk for c in right_non_keys)


def workaround(p):
    import polars as pl

    left = pl.LazyFrame(p["left"])
    right = pl.LazyFrame(p["right"])
    kwargs = {
        "left_on": p["left_on"],
        "right_on": p["right_on"],
        "how": p.get("how", "inner"),
        "suffix": p.get("suffix", "_right"),
    }
    if p.get("coalesce") is not None:
        kwargs["coalesce"] = p["coalesce"]
    query = left.join(right, **kwargs)
    if p["op"] in ("select", "select_unused"):
        query = query.select(p["target"])
    elif p["op"] == "filter":
        query = query.filter(pl.col(p["target"]) == p["value"])
    frame = query.collect(engine=p.get("engine", "in-memory"), optimizations=pl.QueryOptFlags.none())
    key = lambda row: tuple((0, 0, "") if v is None else (1, 0, v) if isinstance(v, (int, float)) else (2, 0, str(v)) for v in row)
    return sorted([list(row) for row in frame.rows()], key=key)
