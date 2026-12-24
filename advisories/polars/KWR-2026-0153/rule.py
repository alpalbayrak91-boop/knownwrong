import random


def _rand_decimal(rng: random.Random):
    sign = "-" if rng.random() < 0.25 else ""
    lhs = rng.choice(["", "0", "1", "2", "12"])
    if lhs == "":
        # Keep a valid fractional part when integer part is omitted.
        lz = rng.choice(["0", "00", ""])
        tail = rng.choice(["4", "21", "05"])
        return f"{sign}.{lz}{tail}"
    lz = rng.choice(["", "", "0", "00"])
    tail = rng.choice(["0", "2", "4", "21", "41", "213", "20", "00"])
    return f"{sign}{lhs}.{lz}{tail}"


def sample(rng: random.Random):
    api = rng.choice(["expr", "series"])
    n = rng.randint(1, 4)
    values = [_rand_decimal(rng) for _ in range(n)]
    if rng.random() < 0.2:
        values.append(None)
    return {"api": api, "values": values}


def _inferred_scale(values):
    scale = 0
    for s in values:
        if s is None:
            continue
        frac = s.partition(".")[2]
        sig = len(frac.lstrip("0"))
        if sig > scale:
            scale = sig
    return scale


def applies(p):
    values = p["values"]
    inferred = _inferred_scale(values)
    for s in values:
        if s is None:
            continue
        frac = s.partition(".")[2]
        if frac.startswith("0") and len(frac.lstrip("0")) > 0 and len(frac) > inferred:
            return True
    return False


def workaround(p):
    import polars as pl

    non_null = [s for s in p["values"] if s is not None]
    scale = max((len(s.partition(".")[2]) for s in non_null), default=0)
    if p.get("api") == "series":
        out = pl.Series("dec", p["values"], dtype=pl.String).cast(pl.Decimal(scale=scale))
    else:
        df = pl.DataFrame({"dec": p["values"]}, schema={"dec": pl.String})
        out = df.with_columns(pl.col("dec").cast(pl.Decimal(scale=scale)))["dec"]
    return [None if v is None else float(v) for v in out.to_list()]
