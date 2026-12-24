import math
import random


def sample(rng: random.Random):
    if rng.random() < 0.7:
        via = rng.choice(["arg", "init"])
        if rng.random() < 0.5:
            mag = 10 ** rng.uniform(-5.0, math.log10(0.25))
        else:
            mag = rng.uniform(0.4, 1.0) if rng.random() < 0.5 else rng.uniform(0.4, 5.0)
        # Keep negative theta >= -1.0 to avoid the separate 0.14.0 regression at theta < -1.0.
        sign = 1.0 if mag > 1.0 else rng.choice([-1.0, 1.0])
        theta = round(sign * mag, 8)
        if theta == 0.0:
            theta = 1e-5
        return {"fn": "tau", "via": via, "theta": theta}
    if rng.random() < 0.5:
        mag = 10 ** rng.uniform(-5.0, math.log10(0.025))
        sign = rng.choice([-1.0, 1.0])
    else:
        mag = rng.uniform(0.15, 0.45)
        sign = 1.0
    return {"fn": "theta_from_tau", "tau": round(sign * mag, 8) or 1e-5}


def applies(p):
    if p["fn"] == "theta_from_tau":
        return 0.0 < abs(p["tau"]) <= 0.025
    return 0.0 < abs(p["theta"]) <= 0.25


def workaround(p):
    from scipy.optimize import brentq
    from statsmodels.distributions.copula.archimedean import FrankCopula

    def taylor_tau(x):
        return x / 9.0 - x ** 3 / 900.0 + x ** 5 / 52920.0 - x ** 7 / 2721600.0

    if p["fn"] == "theta_from_tau":
        if abs(p["tau"]) <= 0.1:
            return float(brentq(lambda x: taylor_tau(x) - p["tau"], -1.0, 1.0))
        return float(FrankCopula().theta_from_tau(p["tau"]))
    if abs(p["theta"]) <= 1.0:
        return float(taylor_tau(p["theta"]))
    return float(FrankCopula().tau(p["theta"]))
