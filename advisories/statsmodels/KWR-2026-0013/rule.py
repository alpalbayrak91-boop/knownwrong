import math
import random


def sample(rng: random.Random):
    fn = rng.choice(["samplesize", "power"])
    alt = rng.choice(["two-sided", "larger", "smaller"])
    p2 = rng.uniform(0.15, 0.75)
    delta = rng.uniform(0.05, 0.2)
    if alt == "smaller" or (alt == "two-sided" and rng.random() < 0.5):
        p1 = max(0.03, p2 - delta)
    else:
        p1 = min(0.97, p2 + delta)
    if abs(p1 - p2) < 0.02:
        p1 = p2 + 0.1 if p2 < 0.8 else p2 - 0.1
    ratio = 1.0 if rng.random() < 0.45 else rng.choice([0.25, 0.5, 0.75, 1.5, 2.0, 3.0, 4.0])
    alpha = rng.choice([0.01, 0.05, 0.1])
    if fn == "samplesize":
        return {"fn": fn, "p1": p1, "p2": p2, "ratio": ratio, "power": rng.choice([0.7, 0.8, 0.9]),
                "alpha": alpha, "alternative": alt}
    return {"fn": fn, "p1": p1, "p2": p2, "ratio": ratio, "nobs1": rng.randint(40, 250),
            "alpha": alpha, "alternative": alt}


def applies(p):
    return p["ratio"] != 1.0


def workaround(p):
    from statsmodels.stats.power import normal_power_het, normal_sample_size_one_tail
    p1, p2, ratio = p["p1"], p["p2"], p["ratio"]
    diff = p1 - p2
    p_pool = (p1 + ratio * p2) / (1.0 + ratio)
    std_null = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 + 1.0 / ratio))
    std_alt = math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2) / ratio)
    if p["fn"] == "samplesize":
        alpha = p["alpha"] / 2.0 if p["alternative"] == "two-sided" else p["alpha"]
        return float(normal_sample_size_one_tail(diff, p["power"], alpha, std_null=std_null, std_alternative=std_alt))
    return float(normal_power_het(diff, p["nobs1"], p["alpha"], std_null=std_null, std_alternative=std_alt,
                                  alternative=p["alternative"]))
