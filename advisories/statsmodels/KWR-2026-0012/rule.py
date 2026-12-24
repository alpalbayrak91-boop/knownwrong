import math
import random


def sample(rng: random.Random):
    family = rng.choice(["Poisson", "Poisson", "Gamma", "Gaussian"])
    if family == "Poisson":
        attr = rng.choice(["llnull", "null", "null_deviance"])
    else:
        attr = rng.choice(["null", "null_deviance"])
    n = rng.randint(6, 12)
    design = rng.choice(["ones", "multi", "multi"])
    container = rng.choice(["numpy", "pandas", "formula"] if design == "multi" else ["numpy", "pandas"])
    x = [round(rng.uniform(-1.0, 1.5), 3) for _ in range(n)]
    y = [round(rng.uniform(1.5, 12.0), 1) if family != "Poisson" else float(rng.randint(2, 14)) for _ in range(n)]

    mode = rng.choice(["exp_var", "off_var", "both_var", "exp_const", "off_const", "none", "cancel"])
    if family == "Gaussian" and mode in ("exp_var", "both_var", "exp_const", "cancel"):
        mode = rng.choice(["off_var", "off_const", "none"])

    exposure, offset = None, None
    if mode == "exp_var":
        exposure = [round(rng.uniform(1.5, 9.0), 2) for _ in range(n)]
    elif mode == "off_var":
        offset = [round(rng.uniform(-0.8, 1.2), 2) for _ in range(n)]
    elif mode == "both_var":
        exposure = [round(rng.uniform(1.5, 8.0), 2) for _ in range(n)]
        offset = [round(rng.uniform(-0.5, 0.8), 2) for _ in range(n)]
    elif mode == "exp_const":
        exposure = [round(rng.uniform(1.0, 5.0), 2)] * n
    elif mode == "off_const":
        offset = [round(rng.uniform(-1.0, 1.5), 2)] * n
    elif mode == "cancel":
        exposure = [round(rng.uniform(1.5, 8.0), 2) for _ in range(n)]
        offset = [-math.log(e) for e in exposure]

    fw = [float(rng.randint(1, 3)) for _ in range(n)] if rng.random() < 0.25 else None
    vw = [round(rng.uniform(0.5, 2.5), 2) for _ in range(n)] if rng.random() < 0.25 else None

    return {
        "family": family,
        "attr": attr,
        "design": design,
        "container": container,
        "y": y,
        "x": x,
        "exposure": exposure,
        "offset": offset,
        "freq_weights": fw,
        "var_weights": vw,
    }


def applies(p):
    n = len(p["y"])
    exp_arr = p["exposure"] if p["exposure"] is not None else [1.0] * n
    off_arr = p["offset"] if p["offset"] is not None else [0.0] * n
    if p["family"] == "Gaussian":
        combined = list(off_arr)
    else:
        combined = [o + math.log(e) for o, e in zip(off_arr, exp_arr)]
    return max(combined) - min(combined) > 1e-12


def workaround(p):
    import numpy as np
    import statsmodels.api as sm

    y = np.asarray(p["y"], dtype=float)
    ones = np.ones((len(y), 1))
    fam = (
        sm.families.Poisson() if p["family"] == "Poisson"
        else sm.families.Gamma(sm.families.links.log()) if p["family"] == "Gamma"
        else sm.families.Gaussian()
    )
    kw = {}
    if p["exposure"] is not None:
        kw["exposure"] = np.asarray(p["exposure"], dtype=float)
    if p["offset"] is not None:
        kw["offset"] = np.asarray(p["offset"], dtype=float)
    if p["freq_weights"] is not None:
        kw["freq_weights"] = np.asarray(p["freq_weights"], dtype=float)
    if p["var_weights"] is not None:
        kw["var_weights"] = np.asarray(p["var_weights"], dtype=float)
    null_res = sm.GLM(y, ones, family=fam, **kw).fit()
    if p["attr"] == "null":
        return [float(v) for v in np.asarray(null_res.fittedvalues, dtype=float).tolist()]
    if p["attr"] == "llnull":
        return float(null_res.llf)
    return float(null_res.deviance)
