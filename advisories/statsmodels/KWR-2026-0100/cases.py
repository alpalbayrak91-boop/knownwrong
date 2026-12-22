"""MixedLM.get_fe_params zeroes group-constant fixed effects when a scalar
random-intercept variance is below tol (1e-10)."""
import math


def cases():
    # 6 subjects x 2 conditions; grp is constant within subject, cond varies within subject.
    # y = 10 + 5*grp + 2*cond + small deterministic noise.
    y = []
    for s in range(6):
        g = s % 2
        for k in range(2):
            y.append(10.0 + 5.0 * g + 2.0 * k + 0.1 * ((s * 7 + k * 3) % 5 - 2))
    base = {"y": y, "n_subj": 6, "n_cond": 2}
    return [
        ("var_re = 0.0", True, dict(base, var_re=0.0)),
        ("var_re = 1e-12", True, dict(base, var_re=1e-12)),
        ("var_re = 9.9e-11", True, dict(base, var_re=9.9e-11)),
        ("var_re = 1e-10 (at tol)", False, dict(base, var_re=1e-10)),
        ("var_re = 1e-9", False, dict(base, var_re=1e-9)),
        ("var_re = 1.0", False, dict(base, var_re=1.0)),
    ]


def observed(p):
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf

    n_subj, n_cond = p["n_subj"], p["n_cond"]
    subj = np.repeat(np.arange(n_subj), n_cond)
    cond = np.tile(np.arange(n_cond), n_subj)
    grp = np.where(subj % 2 == 0, 0, 1)
    df = pd.DataFrame({"subj": subj, "grp": grp, "cond": cond, "y": p["y"]})
    model = smf.mixedlm("y ~ grp + cond", df, groups=df["subj"])
    fe, _ = model.get_fe_params(np.array([[p["var_re"]]]), np.array([]))
    return [float(v) for v in fe]


def expected(p):
    # With Var(RE) -> 0 the mixed model reduces to OLS on the same design
    # (the random-effect covariance contributes nothing to the GLS weights).
    # Solve the normal equations X'X b = X'y by Gaussian elimination.
    n_subj, n_cond = p["n_subj"], p["n_cond"]
    X, y = [], []
    for s in range(n_subj):
        g = s % 2
        for k in range(n_cond):
            X.append([1.0, float(g), float(k)])
            y.append(p["y"][s * n_cond + k])
    k = 3
    A = [[sum(X[i][a] * X[i][b] for i in range(len(X))) for b in range(k)] for a in range(k)]
    b = [sum(X[i][a] * y[i] for i in range(len(X))) for a in range(k)]
    # Gaussian elimination with partial pivoting
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(A[r][col]))
        A[col], A[piv] = A[piv], A[col]
        b[col], b[piv] = b[piv], b[col]
        for r in range(col + 1, k):
            f = A[r][col] / A[col][col]
            for c in range(col, k):
                A[r][c] -= f * A[col][c]
            b[r] -= f * b[col]
    beta = [0.0] * k
    for r in range(k - 1, -1, -1):
        beta[r] = (b[r] - sum(A[r][c] * beta[c] for c in range(r + 1, k))) / A[r][r]
    return beta
