import math
import random


def sample(rng: random.Random):
    fn = rng.choice(["least_squares", "least_squares", "curve_fit"])
    method = rng.choice(["trf", "dogbox"])
    loss = rng.choice(["soft_l1", "soft_l1", "soft_l1", "linear", "huber", "cauchy", "arctan"])
    dtype = rng.choice(["float64", "float64", "float64", "float32"])
    if fn == "curve_fit":
        dtype = "float64"
    x0 = rng.choice([-2.0, -1.0, 0.0, 0.5, 1.5])
    delta = rng.choice([-4.0, -2.5, -1.5, 1.5, 2.5, 5.0])
    target = x0 + delta

    if dtype == "float32":
        if rng.random() < 0.35:
            x0, target, scale = 0.0, rng.choice([1.0, 2.0, -1.5]), 2e-4
            f_scale = rng.choice([1.0, 1e-3])
        else:
            scale = 1.0
            z_target = rng.choice([1e-10, 4e-8, 2e-7, 1e-6, 1e-4, 1e-2, 1.0])
            f_scale = abs(delta) / math.sqrt(z_target)
    else:
        scale = rng.choice([0.5, 1.0, 5.0])
        z_target = rng.choice([
            1e-19, 9e-18, 1e-16, 4e-16, 8e-16, 2e-15,
            1e-13, 1e-10, 1e-6, 1e-2, 1.0,
        ])
        eff_span = abs(delta) * (3.0 if fn == "curve_fit" else 1.0)
        f_scale = (scale * eff_span) / math.sqrt(z_target)

    return {
        "fn": fn,
        "x0": x0,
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
    mult = 3.0 if p.get("fn") == "curve_fit" else 1.0
    z_max = (p["scale"] * mult * abs(p["x0"] - p["target"]) / p["f_scale"]) ** 2
    if p["dtype"] == "float32":
        return z_max <= 2e-6
    return z_max <= 4e-15


def workaround(p):
    import numpy as np
    from scipy.optimize import least_squares, curve_fit

    def safe_soft_l1(z):
        z = np.asarray(z)
        t = 1 + z
        rho = np.empty((3,) + z.shape, dtype=z.dtype)
        rho[0] = 2 * z / (t ** 0.5 + 1)
        rho[1] = t ** -0.5
        rho[2] = -0.5 * t ** -1.5
        return rho

    dt = getattr(np, p.get("dtype", "float64"))
    scale = p.get("scale", 1.0)
    if p.get("fn", "least_squares") == "curve_fit":
        xdata = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        ydata = scale * p["target"] * xdata
        popt, _ = curve_fit(
            lambda x, a: (scale * a * x).astype(dt),
            xdata,
            ydata,
            p0=[p["x0"]],
            method=p["method"],
            loss=safe_soft_l1,
            f_scale=p["f_scale"],
        )
        return float(popt[0])
    kw = {"diff_step": 3.5e-4, "gtol": 1e-12} if p.get("dtype") == "float32" else {"gtol": 1e-12}
    res = least_squares(
        lambda x: (scale * (x - p["target"])).astype(dt),
        [p["x0"]],
        loss=safe_soft_l1,
        f_scale=p["f_scale"],
        method=p["method"],
        **kw,
    )
    return float(res.x[0])
