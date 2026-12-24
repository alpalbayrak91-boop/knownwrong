"""Rule for KWR-2026-0166: truncnorm.cdf upper-tail and truncnorm.sf lower-tail cancellation."""


def sample(rng):
    fn = rng.choice(["cdf", "sf"])
    loc = rng.choice([0.0, 0.0, -5.0, 10.0, 100.0])
    scale = rng.choice([1.0, 1.0, 0.5, 2.5])
    regime = rng.choice([
        "far_upper", "far_upper", "near_upper", "above_30",
        "far_lower", "far_lower", "near_lower", "below_m30",
        "central", "endpoint",
    ])
    width = rng.uniform(0.5, 4.0)
    if regime == "far_upper":
        a = round(rng.uniform(8.4, 29.5), 2)
        b = round(a + width, 2)
    elif regime == "near_upper":
        a = round(rng.uniform(7.2, 8.4), 2)
        b = round(a + width, 2)
    elif regime == "above_30":
        a = round(rng.uniform(30.5, 35.0), 2)
        b = round(a + width, 2)
    elif regime == "far_lower":
        b = round(rng.uniform(-29.5, -8.4), 2)
        a = round(b - width, 2)
    elif regime == "near_lower":
        b = round(rng.uniform(-8.4, -7.2), 2)
        a = round(b - width, 2)
    elif regime == "below_m30":
        b = round(rng.uniform(-35.0, -30.5), 2)
        a = round(b - width, 2)
    elif regime == "central":
        a = round(rng.uniform(-5.5, 5.5), 2)
        b = round(a + width, 2)
    else:  # endpoint
        a = round(rng.uniform(9.0, 20.0), 2) if fn == "cdf" else round(rng.uniform(-20.0, -9.0), 2)
        b = round(a + width, 2)

    if regime == "endpoint":
        z = rng.choice([a, b, a - 1.0, b + 1.0])
    else:
        frac = rng.uniform(0.1, 0.9)
        z = a + frac * (b - a)

    x = loc + scale * z
    return {"fn": fn, "a": a, "b": b, "x": x, "loc": loc, "scale": scale}


def applies(p):
    a, b = p["a"], p["b"]
    z = (p["x"] - p.get("loc", 0.0)) / p.get("scale", 1.0)
    if not (a < z < b):
        return False
    if p.get("fn", "cdf") == "cdf":
        return 7.0 <= a <= 30.0
    return -30.0 <= b <= -7.0


def workaround(p):
    from scipy.special import ndtr
    from scipy.stats import truncnorm

    a, b = p["a"], p["b"]
    loc = p.get("loc", 0.0)
    scale = p.get("scale", 1.0)
    z = (p["x"] - loc) / scale
    fn = p.get("fn", "cdf")

    if fn == "cdf":
        if z <= a:
            return 0.0
        if z >= b:
            return 1.0
        if a > 0 and a <= 30.0:
            return float((ndtr(-a) - ndtr(-z)) / (ndtr(-a) - ndtr(-b)))
        return float(truncnorm.cdf(p["x"], a, b, loc=loc, scale=scale))

    if z <= a:
        return 1.0
    if z >= b:
        return 0.0
    if b < 0 and b >= -30.0:
        return float((ndtr(b) - ndtr(z)) / (ndtr(b) - ndtr(a)))
    return float(truncnorm.sf(p["x"], a, b, loc=loc, scale=scale))
