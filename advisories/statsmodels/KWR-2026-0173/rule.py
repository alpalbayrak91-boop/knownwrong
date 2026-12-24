import math
import random


def sample(rng: random.Random):
    if rng.random() < 0.65:
        via = rng.choice(["arg", "init"])
        r = rng.random()
        if r < 0.45:
            mag = 10 ** rng.uniform(-5.0, math.log10(0.31))
            sign = rng.choice([-1.0, 1.0])
        elif r < 0.7:
            mag = rng.uniform(0.25, 1.0)
            sign = rng.choice([-1.0, 1.0])
        else:
            mag = rng.uniform(1.0, 5.0)
            sign = 1.0
        theta = round(sign * mag, 8)
        if theta == 0.0:
            theta = 1e-5
        return {"fn": "tau", "via": via, "theta": theta}
    r = rng.random()
    if r < 0.5:
        mag = 10 ** rng.uniform(-5.0, math.log10(0.105))
        sign = rng.choice([-1.0, 1.0])
    elif r < 0.7:
        mag = rng.uniform(0.05, 0.11)
        sign = rng.choice([-1.0, 1.0])
    else:
        mag = rng.uniform(0.105, 0.45)
        sign = 1.0
    tau = round(sign * mag, 8)
    if tau == 0.0:
        tau = 1e-5
    return {"fn": "theta_from_tau", "tau": tau}


def applies(p):
    if p["fn"] == "theta_from_tau":
        return 0.0 < abs(p["tau"]) <= 0.105
    return 0.0 < abs(p["theta"]) <= 0.31


def workaround(p):
    from scipy.optimize import brentq
    from statsmodels.distributions.copula.archimedean import FrankCopula

    def taylor_tau(x):
        return x / 9.0 - x ** 3 / 900.0 + x ** 5 / 52920.0 - x ** 7 / 2721600.0

    if p["fn"] == "theta_from_tau":
        if abs(p["tau"]) <= 0.11:
            return float(brentq(lambda x: taylor_tau(x) - p["tau"], -1.0, 1.0))
        return float(FrankCopula().theta_from_tau(p["tau"]))
    if abs(p["theta"]) <= 1.0:
        return float(taylor_tau(p["theta"]))
    return float(FrankCopula().tau(p["theta"]))
