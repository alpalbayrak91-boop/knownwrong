import math
import random

FUNCS = ["cdf", "sf", "logcdf", "logsf", "pdf", "logpdf"]


def _skew(rng):
    r = rng.random()
    if r < 0.12:
        return 0.0
    if r < 0.22:
        return rng.choice([-2.0, 2.0])
    g = math.exp(rng.uniform(math.log(0.005), math.log(20)))
    return round(g, 4) * rng.choice([-1, 1])


def sample(rng: random.Random):
    func = rng.choices(FUNCS + ["entropy", "expect", "expect_window"], [3, 3, 2, 2, 3, 3, 2, 1, 1])[0]
    skew = _skew(rng)
    loc, scale = (0.0, 1.0) if rng.random() < 0.6 else (round(rng.uniform(-5, 5), 2), round(rng.uniform(0.2, 4), 2))
    if func == "entropy":
        if skew != 0 and (abs(skew) < 0.1 or abs(skew) > 2.5):
            skew = rng.choice([-1, 1]) * round(rng.uniform(0.1, 2.5), 2)
        return {"func": func, "skew": skew, "loc": loc, "scale": scale}
    if func == "expect":
        if skew != 0 and (abs(skew) < 0.1 or abs(skew) > 2.5):
            skew = rng.choice([-1, 1]) * round(rng.uniform(0.1, 2.5), 2)
        return {"func": func, "skew": skew, "loc": loc, "scale": scale}
    if func == "expect_window":
        skew = rng.choice([-1, 1]) * round(rng.uniform(0.1, 2.5), 2) if skew == 0 or abs(skew) < 0.1 or abs(skew) > 3 else skew
        edge = -2.0 / skew if skew else None                  # end of the support, in standardized units
        lo = round(rng.uniform(-1.2, 0.0), 2)
        hi = round(lo + rng.uniform(0.3, 1.5), 2)
        if edge is not None and (edge - 0.3 < hi if skew < 0 else edge + 0.3 > lo):
            lo, hi = (-0.9, 0.2) if skew < 0 and edge > 0.5 else (-0.2, 0.9)
            if edge is not None and (edge - 0.3 < hi if skew < 0 else edge + 0.3 > lo):
                skew = 0.5 * (1 if skew > 0 else -1)
        return {"func": func, "skew": skew, "loc": loc, "scale": scale, "lo": lo, "hi": hi}
    # a point of the support, one close to its end, or one beyond it
    edge = -2.0 / skew if skew else None
    where = rng.random()
    if edge is not None and where < 0.3:
        z = edge + (rng.uniform(0.01, 4) if skew < 0 else -rng.uniform(0.01, 4))      # beyond the end
    elif edge is not None and where < 0.45 and abs(edge) < 6:
        z = edge - (rng.uniform(0.01, 2) if skew < 0 else -rng.uniform(0.01, 2))      # just inside
    else:
        z = rng.uniform(-3.5, 3.5)
    return {"func": func, "x": round(loc + scale * z, 4), "skew": skew, "loc": loc, "scale": scale}


def _beyond_support(p):
    z = (p["x"] - p["loc"]) / p["scale"]
    return (p["skew"] > 0 and z <= -2.0 / p["skew"]) or (p["skew"] < 0 and z >= -2.0 / p["skew"])


def applies(p):
    f, k = p["func"], p["skew"]
    if f in ("cdf", "sf", "logcdf", "logsf"):
        return k < 0 or (k != 0 and _beyond_support(p))
    if f == "pdf":
        return abs(k) == 2.0 and _beyond_support(p)
    if f == "logpdf":
        return k != 0 and _beyond_support(p)
    if f in ("entropy", "expect"):
        return abs(k) == 2.0
    return k < 0                                # expect_window


def workaround(p):
    import math
    from scipy.stats import pearson3

    f, k = p["func"], p["skew"]
    loc, scale = p.get("loc", 0.0), p.get("scale", 1.0)
    if f in ("cdf", "sf", "logcdf", "logsf", "pdf", "logpdf"):
        if k != 0 and _beyond_support(p):
            # outside the support the answer is known: probabilities 0 or 1, density 0
            lower = (k > 0)                                   # beyond the lower end (True) or the upper end (False)
            low_tail = {"cdf": 0.0, "sf": 1.0, "logcdf": -math.inf, "logsf": 0.0}
            if f in ("pdf",):
                return 0.0
            if f == "logpdf":
                return -math.inf
            v = low_tail[f] if lower else {"cdf": 1.0, "sf": 0.0, "logcdf": 0.0, "logsf": -math.inf}[f]
            return v
        z = (p["x"] - loc) / scale
        if k < 0 and f in ("cdf", "sf", "logcdf", "logsf"):
            # mirror image: the distribution with skew k at z is the one with skew -k at -z, tails exchanged
            other = {"cdf": "sf", "sf": "cdf", "logcdf": "logsf", "logsf": "logcdf"}[f]
            return float(getattr(pearson3, other)(-z, -k))
        out = float(getattr(pearson3, f)(z, k))
        return out - math.log(scale) if f == "logpdf" else (out / scale if f == "pdf" else out)
    if f in ("entropy", "expect"):
        k2 = math.copysign(2.0 - 1e-9, k) if abs(k) == 2.0 else k           # alpha = 1 exactly is the bad spot
        if f == "entropy":
            return [float(pearson3.entropy(k2, loc=loc, scale=scale)), 1e-4]
        return [float(pearson3.expect(lambda x: x * x, args=(k2,), loc=loc, scale=scale)), 1e-4]
    # expect_window with negative skew: mirror image
    v = pearson3.expect(lambda x: x, args=(-k,), lb=-p["hi"], ub=-p["lo"], conditional=True)
    if k < 0:
        return [float(loc - scale * v), 1e-4]
    return [float(pearson3.expect(lambda x: x, args=(k,), loc=loc, scale=scale, lb=loc + scale * p["lo"],
                                  ub=loc + scale * p["hi"], conditional=True)), 1e-4]
