import math
import random


def sample(rng: random.Random):
    fn = rng.choice(["rolling_mean", "rolling_sum", "rolling_var", "rolling_std", "rolling_min", "rolling_max"])
    dtype = rng.choice(["Float64", "Float32", "Int64"])
    w = rng.choice([2, 3, 4, 5, 6])
    n = rng.randint(0, w + 3)
    if dtype == "Int64":
        vals = [rng.randint(-10, 20) for _ in range(n)]
    else:
        vals = [float(rng.randint(-10, 20)) for _ in range(n)]
    # Avoid constant rolling_std windows where Polars 1.33.0 can suffer float cancellation to NaN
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
    return {"fn": fn, "values": vals, "window": w, "weights": weights, "min_samples": ms, "dtype": dtype}


def applies(p):
    if p["weights"] is None or len(p["values"]) == 0:
        return False
    if p["min_samples"] >= p["window"]:
        return False
    n = len(p["values"])
    w = p["window"]
    left = w // 2
    for i in range(n):
        win_len = min(n, i - left + w) - max(0, i - left)
        if p["min_samples"] <= win_len < w:
            return True
    return False


def workaround(p):
    import polars as pl
    dtype = getattr(pl, p.get("dtype", "Float64"))
    s = pl.Series("a", p["values"], dtype=dtype)
    fn_name = p.get("fn", "rolling_mean")
    vals = p["values"]
    w = p["window"]
    weights = p["weights"]
    n = len(vals)
    full = pl.DataFrame({"a": s}).select(
        getattr(pl.col("a"), fn_name)(window_size=w, weights=weights, min_samples=w, center=True)
    )["a"].to_list()
    if weights is None:
        weights = [1.0] * w
    left = w // 2
    out = []
    for i in range(n):
        if full[i] is not None:
            out.append(float(full[i]))
            continue
        pairs = [(float(weights[j]), float(vals[i + j - left])) for j in range(w) if 0 <= i + j - left < n]
        if len(pairs) < p["min_samples"]:
            out.append(None)
            continue
        if fn_name == "rolling_mean":
            out.append(sum(wt * v for wt, v in pairs) / sum(wt for wt, _ in pairs))
        elif fn_name == "rolling_sum":
            out.append(sum(wt * v for wt, v in pairs))
        elif fn_name in ("rolling_var", "rolling_std"):
            wtot = sum(wt for wt, _ in pairs)
            mean = sum(wt * v for wt, v in pairs) / wtot
            var = max(0.0, sum(wt * v * v for wt, v in pairs) / wtot - mean * mean)
            out.append(var if fn_name == "rolling_var" else math.sqrt(var))
        elif fn_name == "rolling_min":
            out.append(min(wt * v for wt, v in pairs))
        elif fn_name == "rolling_max":
            out.append(max(wt * v for wt, v in pairs))
    return out
