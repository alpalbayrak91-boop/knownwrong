import math
import random


def sample(rng: random.Random):
    kind = rng.choice(["poisson", "poisson", "neginb"])
    rate2 = rng.choice([0.5, 0.8, 1.0, 1.5, 2.0, 4.0])
    if kind == "neginb" and rng.random() < 0.35:
        rate1 = rate2
    else:
        rate1 = round(rate2 * rng.choice([0.8, 0.85, 0.9, 1.0, 1.1, 1.15, 1.25]), 4)
    nobs_ratio = 1.0 if rng.random() < 0.35 else rng.choice([0.2, 0.5, 0.75, 1.5, 2.0, 3.0, 4.0, 8.0])
    method_var = rng.choice(["alt", "score"]) if kind == "poisson" else "alt"
    exposure = rng.choice([0.5, 1.0, 1.5, 2.5])
    dispersion = rng.choice([0.5, 1.0, 1.5]) if kind == "poisson" else rng.choice([0.0, 0.05, 0.1, 0.3])
    return {
        "kind": kind,
        "rate1": rate1,
        "rate2": rate2,
        "nobs1": rng.choice([10, 50, 150, 250, 400, 1000]),
        "nobs_ratio": nobs_ratio,
        "low": rng.choice([0.7, 0.75, 0.8]),
        "upp": rng.choice([1.25, 1.35, 1.5]),
        "method_var": method_var,
        "exposure": exposure,
        "dispersion": dispersion,
        "alpha": rng.choice([0.01, 0.025, 0.05, 0.1]),
    }


def applies(p):
    if p["nobs_ratio"] == 1.0:
        return False
    if p["kind"] == "neginb":
        return p["rate1"] != p["rate2"]
    return True


def workaround(p):
    from scipy.stats import norm
    r1, r2 = p["rate1"], p["rate2"]
    n1, ratio = p["nobs1"], p["nobs_ratio"]
    low, upp = p["low"], p["upp"]
    exp_, disp, alpha = p["exposure"], p["dispersion"], p["alpha"]
    if p["kind"] == "poisson":
        v1 = disp / exp_ * (1.0 / r1 + 1.0 / (ratio * r2))
    else:
        v1 = (1.0 / r1 + 1.0 / (ratio * r2)) / exp_ + disp * (1.0 + 1.0 / ratio)
    if p["method_var"] == "alt":
        v0_low = v0_upp = v1
    else:
        v0_low = disp / exp_ * (low + ratio) ** 2 / (low * ratio * (r1 + ratio * r2))
        v0_upp = disp / exp_ * (upp + ratio) ** 2 / (upp * ratio * (r1 + ratio * r2))
    z = norm.isf(alpha)
    es_low = math.log(r1 / r2) - math.log(low)
    es_upp = math.log(r1 / r2) - math.log(upp)
    p1 = norm.sf((math.sqrt(n1) * es_low - z * math.sqrt(v0_low)) / math.sqrt(v1))
    p2 = norm.cdf((math.sqrt(n1) * es_upp + z * math.sqrt(v0_upp)) / math.sqrt(v1))
    return float(1.0 - p1 - p2)
