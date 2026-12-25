import math
import random

FUNCS = ["cdf", "sf", "logcdf", "logsf", "pdf", "logpdf"]


def _skew(rng, func):
    r = rng.random()
    if r < 0.10:
        return 0.0
    if r < 0.20:
        return rng.choice([-2.0, 2.0])
    if r < 0.28 and func in ("cdf", "sf", "logcdf", "logsf"):
        # Test right around the exact -0.000016 transition (avoiding (-1.6e-5, 0) where 1.6.0 uses normal approx).
        return rng.choice([-0.000017, -0.00002, -0.00005, 0.00002, 0.00005])
    # For pdf/logpdf inside support, SciPy's float64 (a-1)*log(arg) - arg - gammaln(a) loses digits on all releases
    # when a = 4/skew**2 > 4e4, so keep |skew| >= 0.02 there.
    lo_skew = 0.02 if func in ("pdf", "logpdf") else 0.01
    g = math.exp(rng.uniform(math.log(lo_skew), math.log(12.0)))
    return round(g, 4) * rng.choice([-1, 1])


def sample(rng: random.Random):
    func = rng.choices(FUNCS + ["entropy", "expect", "expect_window"], [3, 3, 2, 2, 3, 3, 2, 1, 2])[0]
    skew = _skew(rng, func)
    loc, scale = (0.0, 1.0) if rng.random() < 0.5 else (round(rng.uniform(-5, 5), 2), round(rng.uniform(0.3, 4), 2))
    if func in ("entropy", "expect"):
        if skew != 0 and (abs(skew) < 0.1 or abs(skew) > 2.4):
            skew = rng.choice([-1, 1]) * round(rng.uniform(0.1, 2.4), 2)
        return {"func": func, "skew": skew, "loc": loc, "scale": scale}
    if func == "expect_window":
        skew = rng.choice([-1, 1]) * round(rng.uniform(0.4, 1.8), 2)
        edge = -2.0 / skew
        if rng.random() < 0.35:
            if skew > 0:
                lo = round(edge - rng.uniform(0.2, 1.5), 3)
                hi = round(edge + rng.uniform(0.6, 2.0), 3)
            else:
                lo = round(edge - rng.uniform(0.6, 2.0), 3)
                hi = round(edge + rng.uniform(0.2, 1.5), 3)
        else:
            lo = round(rng.uniform(-0.8, 0.2), 2)
            hi = round(lo + rng.uniform(0.3, 0.8), 2)
        return {"func": func, "skew": skew, "loc": loc, "scale": scale, "lo": lo, "hi": hi}

    edge = -2.0 / skew if abs(skew) >= 0.000016 else None
    where = rng.random()
    if edge is not None and where < 0.28 and abs(edge) < 500:
        z = edge + (rng.uniform(0.02, 3.5) if skew < 0 else -rng.uniform(0.02, 3.5))
    elif where < 0.35:
        # Exact binary-representable boundary endpoint (not strictly beyond!)
        skew = rng.choice([-1.0, -0.5, -0.25, 0.25, 0.5, 1.0])
        z = -2.0 / skew
        loc, scale = 0.0, 1.0
    elif skew < -0.1 and func in ("cdf", "sf", "logcdf", "logsf") and where < 0.40:
        # Near the median for negative skew where CDF and SF both approach 0.5 (right_by_chance).
        a = 4.0 / (skew * skew)
        z = -math.sqrt(a) * ((1.0 - 1.0 / (9.0 * a)) ** 3 - 1.0)
        loc, scale = 0.0, 1.0
    elif edge is not None and where < 0.52 and abs(edge) < 6.0:
        # Stay inside the non-underflowing interior (on 1.6.0, pearson3 lacks _sf so SF < 1e-16 underflows to 0/-inf).
        z = edge - (rng.uniform(0.05, 2.0) if skew < 0 else -rng.uniform(0.05, 2.0))
    else:
        z = round(rng.uniform(-3.0, 3.0), 4)
    x = z if (loc == 0.0 and scale == 1.0) else round(loc + scale * z, 4)
    return {"func": func, "x": x, "skew": skew, "loc": loc, "scale": scale}


def _strictly_beyond(p):
    z = (p["x"] - p.get("loc", 0.0)) / p.get("scale", 1.0)
    k = p["skew"]
    return (k >= 0.000016 and z < -2.0 / k) or (k <= -0.000016 and z > -2.0 / k)


def applies(p):
    f, k = p["func"], p["skew"]
    if f in ("cdf", "sf", "logcdf", "logsf"):
        return k <= -0.000016 or _strictly_beyond(p)
    if f == "pdf":
        return abs(k) == 2.0 and _strictly_beyond(p)
    if f == "logpdf":
        return abs(k) >= 0.000016 and _strictly_beyond(p)
    if f in ("entropy", "expect"):
        return abs(k) == 2.0
    # expect_window (conditional=True)
    return k <= -0.000016 or (k >= 0.000016 and p["lo"] < -2.0 / k)


def workaround(p):
    import math
    from scipy.stats import pearson3

    f, k = p["func"], p["skew"]
    loc, scale = p.get("loc", 0.0), p.get("scale", 1.0)
    if f in ("cdf", "sf", "logcdf", "logsf", "pdf", "logpdf"):
        z = (p["x"] - loc) / scale
        beyond = (k >= 0.000016 and z < -2.0 / k) or (k <= -0.000016 and z > -2.0 / k)
        if beyond:
            lower = (k > 0)
            low_tail = {"cdf": 0.0, "sf": 1.0, "logcdf": -math.inf, "logsf": 0.0}
            if f == "pdf":
                return 0.0
            if f == "logpdf":
                return -math.inf
            return low_tail[f] if lower else {"cdf": 1.0, "sf": 0.0, "logcdf": 0.0, "logsf": -math.inf}[f]
        if k <= -0.000016 and f in ("cdf", "sf", "logcdf", "logsf"):
            other = {"cdf": "sf", "sf": "cdf", "logcdf": "logsf", "logsf": "logcdf"}[f]
            return float(getattr(pearson3, other)(-z, -k))
        out = float(getattr(pearson3, f)(z, k))
        return out - math.log(scale) if f == "logpdf" else (out / scale if f == "pdf" else out)
    if f in ("entropy", "expect"):
        k2 = math.copysign(2.0 - 1e-9, k) if abs(k) == 2.0 else k
        if f == "entropy":
            return [float(pearson3.entropy(k2, loc=loc, scale=scale)), 1e-4]
        return [float(pearson3.expect(lambda x: x * x, args=(k2,), loc=loc, scale=scale)), 1e-4]
    # expect_window: clamp window strictly inside float64 support first, then reflect if skew < 0
    lo, hi = p["lo"], p["hi"]
    if k >= 0.000016:
        edge = -2.0 / k
        while 1.0 + edge * k / 2.0 <= 0.0:
            edge = math.nextafter(edge, math.inf)
        lo = max(lo, edge)
        v = pearson3.expect(lambda x: x, args=(k,), lb=lo, ub=hi, conditional=True)
        return [float(loc + scale * v), 1e-4]
    if k <= -0.000016:
        edge = -2.0 / k
        while 1.0 + edge * k / 2.0 <= 0.0:
            edge = math.nextafter(edge, -math.inf)
        hi = min(hi, edge)
        v = pearson3.expect(lambda x: x, args=(-k,), lb=-hi, ub=-lo, conditional=True)
        return [float(loc - scale * v), 1e-4]
    return [float(pearson3.expect(lambda x: x, args=(k,), loc=loc, scale=scale,
                                  lb=loc + scale * lo, ub=loc + scale * hi, conditional=True)), 1e-4]
