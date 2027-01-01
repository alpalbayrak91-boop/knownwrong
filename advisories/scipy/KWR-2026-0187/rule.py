import math
import random


def sample(rng: random.Random):
    mode = rng.randrange(6)
    if mode == 0:
        a = rng.uniform(-0.23, 0.28)
        if abs(a) < 1e-4:
            a = 0.05
        lo = 0.5 * a * a
        x = rng.uniform(max(lo * 1.01, 1e-6), min(max(lo * 3.5, 0.025), 0.04))
        return {"a": a, "b": 1.0, "x": x}
    if mode == 1:
        a = (10.0 ** rng.uniform(-4.5, -1.5)) * rng.choice([-1.0, 1.0])
        lo = 0.5 * a * a
        x = max(lo * 1.2, 10.0 ** rng.uniform(-7.0, -2.0))
        return {"a": a, "b": 1.0, "x": x}
    if mode == 2:
        a = rng.uniform(0.04, 0.25) * rng.choice([-1.0, 1.0])
        x = rng.uniform(1e-5, 0.48 * a * a)
        return {"a": a, "b": 1.0, "x": x}
    if mode == 3:
        a = rng.uniform(-1.8, -0.35)
        if abs(a + 1.0) < 0.08:
            a = -1.25
        return {"a": a, "b": 1.0, "x": 10.0 ** rng.uniform(-3.5, -0.2)}
    if mode == 4:
        b = rng.choice([0.25, 0.5, 0.75, 1.25, 1.5])
        a = rng.uniform(0.05, 1.2)
        return {"a": a, "b": b, "x": rng.uniform(0.005, 1.5)}
    a = rng.uniform(0.32, 2.3)
    if abs(a - round(a)) < 0.06:
        a += 0.12
    return {"a": a, "b": 1.0, "x": rng.uniform(0.04, 3.0)}


def applies(p):
    a, b, x = p["a"], p["b"], p["x"]
    if b != 1.0 or x <= 0.0 or x >= 1.0:
        return False
    if a == int(a) or not (-0.25 < a < 0.3):
        return False
    if (a * a) / x > 2.0 or (a * a) / x < 1e-15:
        return False
    r = 1.0
    r0 = 0.0
    ra = 0.0
    for k in range(1, 26):
        r = -r * (a + k - 1.0) * (a + k - 1.0) / (k * x)
        ra = abs(r)
        if (k > 5 and ra >= r0) or ra < 1e-15:
            break
        r0 = ra
    return ra >= 1.0 and int(abs(math.log10(ra))) >= 9


def workaround(p):
    from scipy.special import hyperu

    a, b, x = p["a"], p["b"], p["x"]
    if b == 1.0 and 0.0 < x < 1.0 and -0.25 < a < 0.3:
        return float(
            (x + 1.0 + 2.0 * a) * hyperu(a + 1.0, 1.0, x)
            - ((a + 1.0) ** 2) * hyperu(a + 2.0, 1.0, x)
        )
    return float(hyperu(a, b, x))
