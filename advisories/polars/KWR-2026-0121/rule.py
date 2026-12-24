import math
import random


def sample(rng: random.Random):
    fn = rng.choice(["rolling_mean", "rolling_sum", "rolling_var", "rolling_std", "rolling_min", "rolling_max"])
    dtype = rng.choice(["Float64", "Float32", "Int64"])
    w = rng.choice([2, 3, 4, 5])
    n = rng.randint(0, w + 3)
    if dtype == "Int64":
        vals = [rng.randint(-10, 20) for _ in range(n)]
    else:
        vals = [float(rng.randint(-10, 20)) for _ in range(n)]
    if fn == "rolling_std" and len(vals) >= 2 and len(set(vals)) == 1:
        vals[-1] = vals[-1] + (1 if dtype == "Int64" else 1.0)
    if rng.random() < 0.25:
        weights = None
    else:
        weights = [float(rng.choice([1, 2, 3, 5, 7])) for _ in range(w)]
    ms = rng.choice([0, 1, 2, w - 1, w]) if w > 2 else rng.choice([0, 1, 2])
    if fn == "rolling_std" and ms <= 1:
        ms = 2
    if fn == "rolling_std" and dtype == "Float32":
        dtype = "Float64"
    return {"fn": fn, "values": vals, "window_size": w, "weights": weights, "min_samples": ms, "dtype": dtype}


def applies(p):
    if p["weights"] is None:
        return False
    return p["min_samples"] < p["window_size"] and len(p["values"]) >= max(1, p["min_samples"])


def workaround(p):
    import polars as pl
    dtype = getattr(pl, p.get("dtype", "Float64"))
    s = pl.Series("a", p["values"], dtype=dtype)
    fn_name = p.get("fn", "rolling_mean")
    vals = p["values"]
    w = p["window_size"]
    weights = p["weights"]
    full = pl.DataFrame({"a": s}).select(
        getattr(pl.col("a"), fn_name)(window_size=w, weights=weights, min_samples=w)
    )["a"].to_list()
    if weights is None:
        weights = [1.0] * w
    out = []
    for i in range(len(vals)):
        if full[i] is not None:
            out.append(float(full[i]))
            continue
        start = max(0, i - w + 1)
        window = [float(v) for v in vals[start:i + 1]]
        if len(window) < p["min_samples"]:
            out.append(None)
            continue
        used_weights = [float(wt) for wt in weights[w - len(window):]]
        if fn_name == "rolling_mean":
            out.append(sum(v * wt for v, wt in zip(window, used_weights)) / sum(used_weights))
        elif fn_name == "rolling_sum":
            out.append(sum(v * wt for v, wt in zip(window, used_weights)))
        elif fn_name in ("rolling_var", "rolling_std"):
            wtot = sum(used_weights)
            mean = sum(v * wt for v, wt in zip(window, used_weights)) / wtot
            var = max(0.0, sum(v * v * wt for v, wt in zip(window, used_weights)) / wtot - mean * mean)
            out.append(var if fn_name == "rolling_var" else math.sqrt(var))
        elif fn_name == "rolling_min":
            out.append(min(v * wt for v, wt in zip(window, used_weights)))
        elif fn_name == "rolling_max":
            out.append(max(v * wt for v, wt in zip(window, used_weights)))
    return out
