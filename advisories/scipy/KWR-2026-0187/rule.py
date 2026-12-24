import random


def sample(rng: random.Random):
    if rng.random() < 0.5:
        sign = rng.choice([-1.0, 1.0])
        a = sign * (10.0 ** rng.uniform(-2.3, -0.6))
        b = 1.0
        lo = 0.55 * a * a
        hi = 0.046 * (abs(a) ** (1.0 / 3.0))
        if rng.random() < 0.7:
            x = rng.uniform(lo, hi)
        else:
            x = 10.0 ** rng.uniform(-5.0, 0.3)
    else:
        a = rng.choice([0.0, rng.uniform(-0.4, 0.4), rng.uniform(0.3, 1.5)])
        if a == -0.0:
            a = 0.0
        b = rng.choice([0.5, 1.0, 1.0, 1.5])
        x = 10.0 ** rng.uniform(-4.0, 0.3)
    return {"a": round(a, 8), "b": b, "x": round(x, 8)}


def applies(p):
    a, b, x = p["a"], p["b"], p["x"]
    if b != 1.0 or a == 0.0 or abs(a) > 0.25 or x <= 0.0:
        return False
    return 0.5 * a * a < x < 0.05 * (abs(a) ** (1.0 / 3.0))


def workaround(p):
    from scipy.special import hyperu
    a, b, x = p["a"], p["b"], p["x"]
    if b == 1.0:
        return float((x + 1.0 + 2.0 * a) * hyperu(a + 1.0, 1.0, x) - (a + 1.0) ** 2 * hyperu(a + 2.0, 1.0, x))
    return float(hyperu(a, b, x))
