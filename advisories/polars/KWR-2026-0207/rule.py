import math
import random


def sample(rng: random.Random):
    op = rng.choice(["min", "max"])
    method = rng.choice(["pl", "df"])
    dtype = rng.choice(["Float64", "Float32"])
    n_rows = rng.choice([1, 2, 3, 4])
    n_cols = rng.choice([1, 2, 3, 4])
    names = ["a", "b", "c", "d"][:n_cols]
    include_nan = rng.random() < 0.55
    cols = {}
    for name in names:
        has_null = rng.random() < 0.2
        vals = [
            float(rng.choice([-float("inf"), -5.0, 0.0, 1.0, 2.0, 4.0, 7.0, 10.0, float("inf")]))
            for _ in range(n_rows)
        ]
        if include_nan and rng.random() < 0.45:
            vals[rng.randrange(n_rows)] = float("nan")
        if has_null:
            vals[rng.randrange(n_rows)] = None
        cols[name] = vals
    args = list(names)
    rng.shuffle(args)
    return {"op": op, "method": method, "dtype": dtype, "args": args, "cols": cols}


def applies(p):
    args = p["args"]
    cols = p["cols"]
    n_rows = len(cols[args[0]])
    for r in range(n_rows):
        row = [cols[a][r] for a in args if cols[a][r] is not None]
        has_nan = any(math.isnan(v) for v in row)
        has_non_nan = any(not math.isnan(v) for v in row)
        if has_nan and has_non_nan:
            return True
    return False


def workaround(p):
    import math
    import polars as pl

    dtype = getattr(pl, p.get("dtype", "Float64"))
    df = pl.DataFrame({k: pl.Series(k, v, dtype=dtype) for k, v in p["cols"].items()})
    args = p["args"]
    cleaned = df.select([pl.col(a).fill_nan(None) for a in args])
    if p.get("method", "pl") == "df":
        s = getattr(cleaned, p["op"] + "_horizontal")()
    else:
        expr = getattr(pl, p["op"] + "_horizontal")(*args)
        s = cleaned.select(expr).to_series()
    out = s.to_list()
    res = []
    for i, v in enumerate(out):
        if v is None:
            row = [p["cols"][a][i] for a in args]
            if any(x is not None and math.isnan(x) for x in row):
                res.append("nan")
            else:
                res.append(None)
        else:
            res.append(float(v))
    return res
