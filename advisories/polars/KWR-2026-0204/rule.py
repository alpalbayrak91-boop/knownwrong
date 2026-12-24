import random


def _dedup_len(data, keep):
    return len(set(data))


def sample(rng: random.Random):
    kind = rng.choice(["int", "str", "float"])
    size = rng.choice([0, 1, 2, 3, 5, 8, 12, 16])
    if size == 0:
        data = []
    elif rng.random() < 0.4:
        pool = list(range(size))
        rng.shuffle(pool)
        data = pool
    else:
        max_v = max(1, rng.randint(2, max(2, size)))
        data = [rng.randint(0, max_v) for _ in range(size)]
    if kind == "str":
        data = [f"k{v}" for v in data]
    elif kind == "float":
        data = [float(v) for v in data]
    if data and rng.random() < 0.2:
        data[rng.randrange(len(data))] = None

    keep = rng.choice(["last", "last", "last", "first"])
    op = rng.choice(["head", "tail", "slice", "none"])
    u_len = max(1, len(set(data)))
    if op == "slice":
        offset = rng.choice([0, 0, rng.randint(0, u_len), -rng.randint(1, u_len)])
        n = rng.choice([0, rng.randint(1, u_len), u_len + 5])
        return {"data": data, "keep": keep, "op": op, "offset": offset, "n": n}
    if op == "tail":
        n = rng.choice([0, rng.randint(1, u_len)])
        return {"data": data, "keep": keep, "op": op, "n": n}
    if op == "head":
        n = rng.choice([0, rng.randint(1, u_len), u_len + 5])
        return {"data": data, "keep": keep, "op": op, "n": n}
    return {"data": data, "keep": keep, "op": "none", "n": 0}


def applies(p):
    if p["keep"] != "last" or p["op"] == "none":
        return False
    u_len = _dedup_len(p["data"], p["keep"])
    if u_len < 2:
        return False
    op = p["op"]
    if op in ("head", "tail"):
        kept = min(p["n"], u_len)
    else:
        offset, n = p["offset"], p["n"]
        if offset < 0:
            start = u_len + offset
            end = min(u_len, start + n)
            kept = 0 if (end <= 0 or n <= 0) else max(0, end - max(0, start))
        else:
            kept = max(0, min(u_len, offset + n) - offset)
    return 0 < kept < u_len


def workaround(p):
    import polars as pl

    df = pl.LazyFrame({"x": p["data"]}).unique(keep=p["keep"], maintain_order=True).collect()
    op = p["op"]
    if op == "tail":
        df = df.tail(p["n"])
    elif op == "head":
        df = df.head(p["n"])
    elif op == "slice":
        df = df.slice(p["offset"], p["n"])
    return df["x"].to_list()
