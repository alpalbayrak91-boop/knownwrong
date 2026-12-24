import random


def sample(rng: random.Random):
    base = rng.choice(["id", "k", "x"])
    suffix = rng.choice(["_right", "_r", "_dup"])
    collides = rng.random() < 0.6
    right_on = (base + suffix) if collides else rng.choice(["key", "rk", base + "_other"])

    how = rng.choice(["inner", "left", "full"])
    coalesce = True if how == "full" else rng.choice([None, True])
    engine = rng.choice(["in-memory", "streaming"])
    op = rng.choice(["collect", "select", "filter", "select_unused"])

    n_left = rng.randint(1, 5)
    n_right = rng.randint(1, 5)
    left_keys = [rng.randint(1, 6) for _ in range(n_left)]
    names = [rng.choice(["ann", "bob", "cy", "dan", "eve"]) for _ in range(n_left)]
    left = {base: left_keys, "name": names}

    rk_vals = [rng.randint(1, 6) for _ in range(n_right)]
    col_vals = [rng.randint(7, 15) for _ in range(n_right)]
    scores = [rng.randint(0, 9) for _ in range(n_right)]
    right = {base: col_vals, right_on: rk_vals, "score": scores}

    if op == "select_unused":
        target = rng.choice(["name", "score", base])
    else:
        target = rng.choice([base + suffix, base + suffix, "score", "name"])

    if target == "name":
        value = rng.choice(["ann", "bob", "missing"])
    elif target == "score":
        value = rng.choice(scores + [99])
    else:
        value = rng.choice(col_vals + rk_vals)

    return {
        "left": left,
        "right": right,
        "left_on": base,
        "right_on": right_on,
        "how": how,
        "suffix": suffix,
        "coalesce": coalesce,
        "engine": engine,
        "target": target,
        "value": value,
        "op": op,
    }


def applies(p):
    lk, rk = p["left_on"], p["right_on"]
    if lk == rk:
        return False
    how = p.get("how", "inner")
    if how == "full" and not p.get("coalesce"):
        return False
    suffix = p.get("suffix", "_right")
    colliding = [c + suffix for c in p["right"] if c != rk and c in p["left"] and c + suffix == rk]
    if not colliding:
        return False
    op = p["op"]
    if op == "collect":
        return True
    if op in ("select", "select_unused"):
        return p["target"] in colliding
    if op == "filter":
        return not (how == "full" and p["target"] in colliding)
    return False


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
