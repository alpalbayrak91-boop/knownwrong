import math
import random


def sample(rng: random.Random):
    func = rng.choice(["j0", "j0", "jv"])
    sign = rng.choice([-1.0, 1.0])
    if func == "j0":
        if rng.random() < 0.5:
            mag = 10.0 ** rng.uniform(9.0, 22.0)
        else:
            mag = rng.uniform(0.1, 10.0)
    else:
        r = rng.random()
        if r < 0.45:
            mag = 10.0 ** rng.uniform(15.4, 22.0)
        elif r < 0.75:
            mag = 10.0 ** rng.uniform(9.0, 14.0)
        else:
            mag = rng.uniform(0.1, 10.0)
    return {"func": func, "x": sign * mag}


def applies(p):
    ax = abs(p["x"])
    return ax >= 2.5e15 if p.get("func") == "jv" else ax >= 1e9


def workaround(p):
    from scipy.special import j0, jv
    x = p["x"]
    ax = abs(x)
    if ax >= 1e9:
        return float(math.sqrt(1.0 / (math.pi * ax)) * (math.cos(ax) + math.sin(ax)))
    return float(jv(0, x) if p.get("func") == "jv" else j0(x))
