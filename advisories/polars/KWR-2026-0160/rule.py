import math
import random


def _qpy(vals, q, method):
    xs = sorted(v for v in vals if v is not None)
    if not xs:
        return None
    n = len(xs)
    if n == 1 or q == 0.0:
        return float(xs[0])
    if q == 1.0:
        return float(xs[-1])
    if method == "equiprobable":
        return float(xs[max(0, min(n - 1, math.ceil(q * n) - 1))])
    pos = (n - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if method == "lower":
        return float(xs[lo])
    if method == "higher":
        return float(xs[math.ceil(pos)])
    if method == "nearest":
        return float(xs[int(math.floor(pos + 0.5))])
    if method == "midpoint":
        return float((xs[lo] + xs[hi]) / 2.0)
    return float(xs[lo] + (pos - lo) * (xs[hi] - xs[lo]))


def _agg_q(qs, fn):
    if fn == "first":
        return float(qs[0])
    if fn == "last":
        return float(qs[-1])
    if fn == "min":
        return float(min(qs))
    if fn == "max":
        return float(max(qs))
    if fn == "mean":
        return float(sum(qs) / len(qs))
    s = sorted(qs)
    m = len(s)
    return float(s[m // 2] if m % 2 else (s[m // 2 - 1] + s[m // 2]) / 2.0)


def sample(rng: random.Random):
    n_groups = rng.choice([1, 2, 3, 4])
    rows = []
    same_q = rng.random() < 0.25
    shared_q = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0])
    dtype = rng.choice(["Int64", "Float64"])
    for gi in range(n_groups):
        size = rng.randint(2, 5)
        gq = shared_q if same_q else rng.choice([0.0, 0.25, 0.5, 0.75, 1.0])
        for _ in range(size):
            v = rng.randint(-20, 50)
            xv = None if rng.random() < 0.1 else (float(v) if dtype == "Float64" else v)
            qv = shared_q if same_q else min(1.0, max(0.0, gq + rng.choice([0.0, 0.0, 0.1, -0.1])))
            rows.append((gi, xv, qv))
    if rng.random() < 0.5:
        rng.shuffle(rows)
    g = [r[0] for r in rows]
    x = [r[1] for r in rows]
    q = [r[2] for r in rows]
    q_fn = rng.choice(["first", "last", "min", "max", "mean", "median", "literal", "literal"])
    method = rng.choice(["nearest", "higher", "lower", "midpoint", "linear", "equiprobable"])
    mode = rng.choice(["group_by", "lazy_group_by", "over", "dynamic", "rolling"])
    return {"g": g, "x": x, "q": q, "q_fn": q_fn, "method": method, "mode": mode, "dtype": dtype}


def applies(p):
    if p["q_fn"] == "literal":
        return False
    if p["mode"] in ("lazy_dynamic", "lazy_rolling"):
        return False
    rows = list(zip(p["g"], p["x"], p["q"]))
    if p["mode"] in ("dynamic", "rolling"):
        rows.sort(key=lambda r: r[0])
    groups = {}
    for g, x, q in rows:
        groups.setdefault(g, ([], []))[0].append(x)
        groups[g][1].append(q)
    if len(groups) < 2:
        return False
    frame_q = _agg_q([r[2] for r in rows], p["q_fn"])
    for xs, qs in groups.values():
        group_q = _agg_q(qs, p["q_fn"])
        if _qpy(xs, group_q, p["method"]) != _qpy(xs, frame_q, p["method"]):
            return True
    return False


def workaround(p):
    import polars as pl

    x_dtype = pl.Float64 if p["dtype"] == "Float64" else pl.Int64
    df = pl.DataFrame({
        "g": p["g"],
        "x": pl.Series(p["x"], dtype=x_dtype),
        "q": pl.Series(p["q"], dtype=pl.Float64),
    })
    parts = []
    for key in sorted(set(p["g"])):
        part = df.filter(pl.col("g") == key)
        if p["q_fn"] == "literal":
            qv = 0.5
        else:
            qv = float(part.select(getattr(pl.col("q"), p["q_fn"])()).item())
        val = part["x"].quantile(qv, interpolation=p["method"])
        if p["mode"] in ("over", "rolling", "lazy_rolling"):
            parts.append(part.select("g", pl.lit(val, dtype=pl.Float64).alias("v")))
        else:
            parts.append(pl.DataFrame({"g": [key], "v": pl.Series([val], dtype=pl.Float64)}))
    out = pl.concat(parts).sort("g")
    return [None if v is None else float(v) for v in out["v"].to_list()]
