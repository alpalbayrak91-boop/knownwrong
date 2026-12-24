"""GLMResults.null checks hasattr(self, '_offset_exposure') instead of self.model, so it always drops exposure and offset."""
import math


def cases():
    e = [2.0, 4.0, 6.0, 8.0, 3.0, 5.0]
    y = [3.0, 5.0, 7.0, 9.0, 4.0, 8.0]
    x = [0.0, 1.0, 0.5, 1.5, 0.2, 0.8]
    off = [math.log(v) for v in e]
    return [
        ("Poisson multi-col varying exposure llnull", True,
         {"family": "Poisson", "attr": "llnull", "design": "multi", "container": "numpy",
          "y": y, "x": x, "exposure": e, "offset": None, "freq_weights": None, "var_weights": None}),
        ("Poisson multi-col varying offset null_deviance", True,
         {"family": "Poisson", "attr": "null_deviance", "design": "multi", "container": "pandas",
          "y": y, "x": x, "exposure": None, "offset": off, "freq_weights": None, "var_weights": None}),
        ("Gamma(log) varying exposure null", True,
         {"family": "Gamma", "attr": "null", "design": "multi", "container": "numpy",
          "y": y, "x": x, "exposure": e, "offset": None, "freq_weights": None, "var_weights": None}),
        ("Gaussian(id) varying offset null_deviance", True,
         {"family": "Gaussian", "attr": "null_deviance", "design": "multi", "container": "numpy",
          "y": y, "x": x, "exposure": None, "offset": [0.2, -0.4, 0.6, 0.0, 0.3, -0.1],
          "freq_weights": None, "var_weights": None}),
        ("near miss: constant exposure", False,
         {"family": "Poisson", "attr": "llnull", "design": "multi", "container": "numpy",
          "y": y, "x": x, "exposure": [3.0] * len(y), "offset": None, "freq_weights": None, "var_weights": None}),
        ("near miss: constant offset", False,
         {"family": "Poisson", "attr": "null_deviance", "design": "multi", "container": "numpy",
          "y": y, "x": x, "exposure": None, "offset": [1.5] * len(y), "freq_weights": None, "var_weights": None}),
        ("near miss: offset cancels log(exposure)", False,
         {"family": "Poisson", "attr": "llnull", "design": "multi", "container": "numpy",
          "y": y, "x": x, "exposure": e, "offset": [-math.log(v) for v in e], "freq_weights": None, "var_weights": None}),
    ]


def _make_family(name, sm):
    if name == "Poisson":
        return sm.families.Poisson()
    if name == "Gamma":
        return sm.families.Gamma(sm.families.links.log())
    return sm.families.Gaussian()


def observed(p):
    import numpy as np
    import statsmodels.api as sm

    y = np.asarray(p["y"], dtype=float)
    n = len(y)
    X = np.ones((n, 1)) if p["design"] == "ones" else np.column_stack([np.ones(n), np.asarray(p["x"], dtype=float)])
    fam = _make_family(p["family"], sm)
    kw = {}
    if p["exposure"] is not None:
        kw["exposure"] = np.asarray(p["exposure"], dtype=float)
    if p["offset"] is not None:
        kw["offset"] = np.asarray(p["offset"], dtype=float)
    if p["freq_weights"] is not None:
        kw["freq_weights"] = np.asarray(p["freq_weights"], dtype=float)
    if p["var_weights"] is not None:
        kw["var_weights"] = np.asarray(p["var_weights"], dtype=float)

    if p["container"] == "formula" and p["design"] == "multi":
        import pandas as pd
        import statsmodels.formula.api as smf

        df = pd.DataFrame({"y": y, "x": np.asarray(p["x"], dtype=float)})
        res = smf.glm("y ~ x", data=df, family=fam, **kw).fit()
    elif p["container"] == "pandas":
        import pandas as pd

        cols = ["const"] if p["design"] == "ones" else ["const", "x"]
        y_arg = pd.Series(y, name="y")
        X_arg = pd.DataFrame(X, columns=cols)
        pkw = {k: pd.Series(v) for k, v in kw.items()}
        res = sm.GLM(y_arg, X_arg, family=fam, **pkw).fit()
    else:
        res = sm.GLM(y, X, family=fam, **kw).fit()

    val = getattr(res, p["attr"])
    if p["attr"] == "null":
        return [float(v) for v in np.asarray(val, dtype=float).tolist()
                ]
    return float(val)


def expected(p):
    y = p["y"]
    n = len(y)
    exp_arr = p["exposure"] if p["exposure"] is not None else [1.0] * n
    off_arr = p["offset"] if p["offset"] is not None else [0.0] * n
    fw = p["freq_weights"] if p["freq_weights"] is not None else [1.0] * n
    vw = p["var_weights"] if p["var_weights"] is not None else [1.0] * n
    w = [f * v for f, v in zip(fw, vw)]
    a = [o + math.log(e) for o, e in zip(off_arr, exp_arr)]
    fam = p["family"]

    if fam == "Poisson":
        ea = [math.exp(ai) for ai in a]
        rate = sum(wi * yi for wi, yi in zip(w, y)) / sum(wi * eai for wi, eai in zip(w, ea))
        mu = [rate * eai for eai in ea]
        if p["attr"] == "null":
            return mu
        if p["attr"] == "llnull":
            return sum(wi * (yi * math.log(mi) - mi - math.lgamma(yi + 1.0)) for wi, yi, mi in zip(w, y, mu))
        return 2.0 * sum(wi * ((yi * math.log(yi / mi) if yi > 0 else 0.0) - (yi - mi))
                         for wi, yi, mi in zip(w, y, mu))
    if fam == "Gamma":
        ea = [math.exp(ai) for ai in a]
        rate = sum(wi * yi / eai for wi, yi, eai in zip(w, y, ea)) / sum(w)
        mu = [rate * eai for eai in ea]
        if p["attr"] == "null":
            return mu
        return 2.0 * sum(wi * ((yi - mi) / mi - math.log(yi / mi)) for wi, yi, mi in zip(w, y, mu))
    # Gaussian with identity link (offset only).
    b = sum(wi * (yi - oi) for wi, yi, oi in zip(w, y, off_arr)) / sum(w)
    mu = [b + oi for oi in off_arr]
    if p["attr"] == "null":
        return mu
    return sum(wi * (yi - mi) ** 2 for wi, yi, mi in zip(w, y, mu))
