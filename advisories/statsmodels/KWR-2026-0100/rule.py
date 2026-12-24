import math
import random


def sample(rng: random.Random):
    n_subj = rng.choice([6, 8, 10])
    n_cond = rng.choice([2, 3])
    b0 = rng.uniform(5.0, 15.0)
    b1 = rng.uniform(2.0, 8.0)
    b2 = rng.uniform(1.0, 4.0)
    y = []
    for s in range(n_subj):
        g = s % 2
        for k in range(n_cond):
            y.append(round(b0 + b1 * g + b2 * k + rng.gauss(0.0, 0.25), 6))
    mode = rng.choice(["1x1", "1x1", "2x2", "2x2", "vcomp"])
    tol = rng.choice([1e-10, 1e-10, 1e-8])
    if mode == "1x1":
        if rng.random() < 0.5:
            v = rng.choice([0.0, -1e-12, tol * 0.01, tol * 0.5, tol * 0.99])
        else:
            v = rng.choice([tol, tol * 10.0, 0.1, 1.0])
        return {
            "y": y,
            "n_subj": n_subj,
            "n_cond": n_cond,
            "mode": "1x1",
            "api": rng.choice(["formula", "array"]),
            "cov_re": [[v]],
            "vcomp": [],
            "tol": tol,
        }
    if mode == "2x2":
        kind = rng.choice(["int_zero", "slope_zero", "both_zero", "corr_rank1", "full_diag", "full_corr"])
        if kind == "int_zero":
            cov = [[rng.choice([0.0, tol * 0.01]), 0.0], [0.0, rng.choice([0.5, 1.0])]]
        elif kind == "slope_zero":
            cov = [[rng.choice([0.5, 1.0]), 0.0], [0.0, rng.choice([0.0, tol * 0.01])]]
        elif kind == "both_zero":
            cov = [[0.0, 0.0], [0.0, 0.0]]
        elif kind == "corr_rank1":
            d = rng.choice([0.5, 1.0])
            s = rng.choice([-1.0, 1.0])
            cov = [[d, s * d], [s * d, d]]
        elif kind == "full_diag":
            cov = [[rng.choice([0.5, 1.0]), 0.0], [0.0, rng.choice([0.5, 1.0])]]
        else:
            d = rng.choice([0.5, 1.0])
            r = rng.choice([-0.4, 0.4])
            cov = [[d, r * d], [r * d, d]]
        return {
            "y": y,
            "n_subj": n_subj,
            "n_cond": n_cond,
            "mode": "2x2",
            "cov_re": cov,
            "vcomp": [],
            "tol": tol,
        }
    vv = rng.choice([0.0, tol * 0.01, tol * 0.5]) if rng.random() < 0.5 else rng.choice([tol, 0.1, 0.5])
    return {
        "y": y,
        "n_subj": n_subj,
        "n_cond": n_cond,
        "mode": "vcomp",
        "cov_re": [[1.0]],
        "vcomp": [vv],
        "tol": tol,
    }


def applies(p):
    tol = p.get("tol", 1e-10)
    cov = p["cov_re"]
    if len(cov) == 1:
        min_eig = cov[0][0]
    else:
        a, b, c = cov[0][0], cov[0][1], cov[1][1]
        min_eig = 0.5 * ((a + c) - math.hypot(a - c, 2.0 * b))
    if min_eig < tol:
        return True
    return any(v < tol for v in p.get("vcomp", []))


def workaround(p):
    import numpy as np
    import statsmodels.api as sm
    from statsmodels.regression.mixed_linear_model import MixedLM

    n_subj, n_cond = p["n_subj"], p["n_cond"]
    tol = p.get("tol", 1e-10)
    mode = p.get("mode", "1x1")
    cov_re = np.array(p["cov_re"], dtype=float)
    vcomp = p.get("vcomp", [])
    groups = np.array([s for s in range(n_subj) for _ in range(n_cond)])
    X = np.array([[1.0, float(s % 2), float(k)] for s in range(n_subj) for k in range(n_cond)], dtype=float)
    y = np.array(p["y"], dtype=float)
    Z = np.column_stack([np.ones(len(y)), X[:, 2]]) if mode == "2x2" else np.ones((len(y), 1))
    model = MixedLM(y, X, groups=groups, exog_re=Z)

    eigvals, eigvecs = np.linalg.eigh(cov_re)
    cov_clean = (eigvecs * np.where(eigvals >= tol, eigvals, 0.0)) @ eigvecs.T
    n = len(model.endog)
    V = np.eye(n, dtype=float)
    for s in range(n_subj):
        sl = slice(s * n_cond, (s + 1) * n_cond)
        Zg = Z[sl]
        V[sl, sl] += Zg @ cov_clean @ Zg.T
        if mode == "vcomp" and vcomp and vcomp[0] >= tol:
            sub = np.array([k % 2 for k in range(n_cond)])
            V[sl, sl] += vcomp[0] * (sub[:, None] == sub[None, :]).astype(float)
    if np.allclose(V, np.eye(n, dtype=float)):
        res = sm.OLS(model.endog, model.exog).fit()
    else:
        res = sm.GLS(model.endog, model.exog, sigma=V).fit()
    return [float(v) for v in res.params]
