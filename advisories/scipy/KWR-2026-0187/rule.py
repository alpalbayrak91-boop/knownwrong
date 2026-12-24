import math
import random


def sample(rng: random.Random):
    regime = rng.choice(["band_pos", "band_neg", "below_x", "above_x", "large_a"])
    if regime == "band_pos":
        a = rng.uniform(0.005, 0.22)
        x = rng.uniform(max(1e-4, 0.4 * a * a), 0.04)
    elif regime == "band_neg":
        a = -rng.uniform(0.005, 0.22)
        x = rng.uniform(max(1e-4, 0.4 * a * a), 0.04)
    elif regime == "below_x":
        a = rng.uniform(0.05, 0.25) * rng.choice([-1.0, 1.0])
        x = rng.uniform(1e-4, 0.45 * a * a)
    elif regime == "above_x":
        a = rng.uniform(0.01, 0.25) * rng.choice([-1.0, 1.0])
        x = rng.uniform(0.05, 2.0)
    else:
        a = rng.uniform(0.35, 2.0)
        x = rng.uniform(0.005, 2.0)
    return {"a": a, "b": 1.0, "x": x}


def applies(p):
    a, b, x = p["a"], p["b"], p["x"]
    if b != 1.0 or x <= 0.0 or x >= 1.0:
        return False
    if a == int(a) or not (-0.25 < a < 0.3):
        return False
    if (a * a) / x > 2.0:
        return False
    # Exact chgul divergence check from specfun.h: k runs 1..25, breaks once
    # (k > 5 and ra >= r0) or ra < 1e-15, and triggers id = int(|log10(ra)|) >= 9.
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
