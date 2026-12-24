import random


def sample(rng: random.Random):
    method = rng.choice(["trf", "dogbox"])
    loss = rng.choice(["soft_l1", "soft_l1", "soft_l1", "linear", "huber", "cauchy", "arctan"])
    dtype = rng.choice(["float64", "float64", "float64", "float32"])
    target = rng.choice([1.0, 2.0, 3.0, -2.0, -3.0])
    if dtype == "float32":
        scale = rng.choice([2e-4, 1.0])
        f_scale = rng.choice([1.0, 1e4])
    else:
        scale = 1.0
        f_scale = rng.choice([1e10, 1e9, 5e8, 1e6, 1e3, 1.0])
    return {
        "x0": 0.0,
        "target": target,
        "f_scale": f_scale,
        "loss": loss,
        "method": method,
        "dtype": dtype,
        "scale": scale,
    }


def applies(p):
    if p["loss"] != "soft_l1" or p["method"] not in ("trf", "dogbox"):
        return False
    z = (p["scale"] * (p["x0"] - p["target"]) / p["f_scale"]) ** 2
    if p["dtype"] == "float32":
        return z <= 5e-7
    return z <= 5e-16


def workaround(p):
    import numpy as np
    from scipy.optimize import least_squares

    dt = getattr(np, p["dtype"])
    scale = p["scale"]
    res = least_squares(
        lambda x: (scale * (x - p["target"])).astype(dt),
        [p["x0"]],
        loss="cauchy",
        f_scale=p["f_scale"],
        method=p["method"],
    )
    return float(res.x[0])
