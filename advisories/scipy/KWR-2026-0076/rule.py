import random


def sample(rng: random.Random):
    df = float(rng.choice([1, 2, 5, 10, 50, 100, 500, 1000, 3000, 5000, 10000]))
    r = rng.random()
    if r < 0.45:
        sign_nc = rng.choice([-1.0, 1.0])
        nc = sign_nc * round(rng.uniform(2.0, 5.0), 4)
        bound = 0.011 * ((abs(nc) - 1.0) ** 2)
        sign_x = rng.choice([-1.0, 1.0])
        x = sign_x * round(rng.uniform(0.0005, bound), 6)
    elif r < 0.65:
        nc = 0.0
        x = round(rng.uniform(-0.5, 0.5), 5)
    elif r < 0.85:
        nc = rng.choice([-1.0, 1.0]) * round(rng.uniform(1.0, 4.0), 4)
        x = 0.0
    else:
        nc = rng.choice([-3.0, -2.0, 2.0, 3.0])
        x = round(rng.uniform(4.5, 8.0), 4)
    return {"df": df, "nc": nc, "x": x}


def applies(p):
    nc, x = p["nc"], p["x"]
    if p["df"] <= 0.0 or nc == 0.0 or x == 0.0:
        return False
    if abs(nc) >= 2.0:
        return abs(x) <= 0.012 * ((abs(nc) - 1.0) ** 2)
    return False


def workaround(p):
    from scipy.stats import nct
    return float(nct.cdf(p["x"], p["df"], p["nc"]))
