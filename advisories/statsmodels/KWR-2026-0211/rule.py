import math
import random


def _balanced_upp_poisson_wald(c1, n1, c2, n2, low):
    r1, r2 = c1 / n1, c2 / n2
    z_low = (r1 - low * r2) / math.sqrt(r1 / n1 + low ** 2 * r2 / n2)
    # Solve z(upp) = -z_low on (r1/r2, 50 * r1/r2)
    lo, hi = r1 / r2, max(20.0 * r1 / r2, low + 1.0)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        z = (r1 - mid * r2) / math.sqrt(r1 / n1 + mid ** 2 * r2 / n2)
        if z > -z_low:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _balanced_upp_poisson_score(c1, n1, c2, n2, low):
    r1, r2 = c1 / n1, c2 / n2
    def z(m):
        r2h = (c1 + c2) / (m * n1 + n2)
        return (r1 - m * r2) / math.sqrt(m * r2h / n1 + m ** 2 * r2h / n2)
    zl = z(low)
    lo, hi = r1 / r2, max(20.0 * r1 / r2, low + 1.0)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if z(mid) > -zl:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def sample(rng: random.Random):
    fn = rng.choice(["poisson", "poisson", "proportions"])
    balanced = rng.random() < 0.4
    if fn == "poisson":
        method = rng.choice(["wald", "score"])
        n1 = float(rng.choice([50, 80, 100, 150]))
        n2 = float(rng.choice([50, 80, 100, 150]))
        c1 = rng.randint(25, 80)
        c2 = rng.randint(20, 60)
        rr = (c1 / n1) / (c2 / n2)
        low = round(rr * rng.uniform(0.55, 0.85), 4)
        if balanced:
            upp = (_balanced_upp_poisson_wald if method == "wald" else _balanced_upp_poisson_score)(c1, n1, c2, n2, low)
        else:
            upp = round(rr * rng.uniform(1.15, 2.2), 4)
        return {"fn": fn, "method": method, "count1": c1, "n1": n1, "count2": c2, "n2": n2, "low": low, "upp": upp}
    n1 = rng.randint(40, 100)
    n2 = rng.randint(40, 100)
    c1 = rng.randint(n1 // 5, 4 * n1 // 5)
    c2 = rng.randint(n2 // 5, 4 * n2 // 5)
    diff = c1 / n1 - c2 / n2
    half = round(rng.uniform(0.08, 0.25), 4)
    low = diff - half
    if balanced:
        upp = diff + half
    else:
        upp = diff + half * rng.choice([0.5, 0.7, 1.4, 1.8])
    return {"fn": fn, "method": "wald", "count1": c1, "n1": n1, "count2": c2, "n2": n2, "low": low, "upp": upp}


def applies(p):
    if p["fn"] == "proportions":
        diff = p["count1"] / p["n1"] - p["count2"] / p["n2"]
        return abs((p["low"] + p["upp"]) - 2.0 * diff) > 1e-9
    r1 = p["count1"] / p["n1"]
    r2 = p["count2"] / p["n2"]
    def z(m):
        if p["method"] == "wald":
            v = r1 / p["n1"] + m ** 2 * r2 / p["n2"]
        else:
            r2h = (p["count1"] + p["count2"]) / (m * p["n1"] + p["n2"])
            v = m * r2h / p["n1"] + m ** 2 * r2h / p["n2"]
        return (r1 - m * r2) / math.sqrt(v)
    return abs(z(p["low"]) + z(p["upp"])) > 1e-6


def workaround(p):
    from statsmodels.stats.proportion import tost_proportions_2indep
    from statsmodels.stats.rates import tost_poisson_2indep
    if p["fn"] == "poisson":
        res = tost_poisson_2indep(
            p["count1"], p["n1"], p["count2"], p["n2"], p["low"], p["upp"], method=p["method"])
    else:
        res = tost_proportions_2indep(
            p["count1"], p["n1"], p["count2"], p["n2"], p["low"], p["upp"],
            method=p["method"], compare="diff")
    return float(max(res.results_larger.pvalue, res.results_smaller.pvalue))
