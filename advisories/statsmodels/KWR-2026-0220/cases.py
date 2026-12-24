"""MNLogit wald_test, t_test, and f_test combine C-raveled params with F-raveled covariance.

The grouped count data below have a closed-form maximum-likelihood fit, so the
correct statistic can be computed in pure standard-library Python for any
numeric contrast matrix (single-row, difference, or multi-row).
"""
import math


def cases():
    counts = [[40, 30, 20], [20, 50, 30], [30, 10, 60]]
    return [
        ("wald_test one-hot row 1", True,
         {"method": "wald_test", "design": "full", "container": "numpy",
          "counts": counts, "rows": [[0, 1, 0, 0, 0, 0]], "use_f": False, "use_t": False}),
        ("t_test difference contrast", True,
         {"method": "t_test", "design": "full", "container": "pandas",
          "counts": counts, "rows": [[0, 1, 0, -1, 0, 0]], "use_f": False, "use_t": False}),
        ("f_test multi-row contrast", True,
         {"method": "f_test", "design": "full", "container": "formula",
          "counts": counts, "rows": [[0, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0]], "use_f": True, "use_t": False}),
        ("near miss: wald_test index 0", False,
         {"method": "wald_test", "design": "full", "container": "numpy",
          "counts": counts, "rows": [[1, 0, 0, 0, 0, 0]], "use_f": False, "use_t": False}),
        ("near miss: two outcomes (1D params)", False,
         {"method": "wald_test", "design": "full", "container": "numpy",
          "counts": [[40, 30], [20, 50], [30, 10]], "rows": [[0, 0, 1]], "use_f": False, "use_t": False}),
        ("near miss: intercept only (1 regressor)", False,
         {"method": "t_test", "design": "intercept", "container": "numpy",
          "counts": counts, "rows": [[0, 1]], "use_f": False, "use_t": False}),
        ("near miss: symmetric contrast", False,
         {"method": "f_test", "design": "full", "container": "numpy",
          "counts": counts, "rows": [[1, 1, 1, 1, 1, 1]], "use_f": True, "use_t": False}),
    ]


def _fit(p):
    import numpy as np
    import statsmodels.api as sm

    counts = p["counts"]
    container = p.get("container", "numpy")
    design = p["design"]
    if container == "formula" and design == "full":
        import pandas as pd
        import statsmodels.formula.api as smf

        rows = []
        for g, cell in enumerate(counts):
            for outcome, n in enumerate(cell):
                row = {"y": outcome}
                for h in range(1, len(counts)):
                    row[f"g{h}"] = float(g == h)
                rows.extend([row] * n)
        rhs = " + ".join(f"g{h}" for h in range(1, len(counts)))
        return smf.mnlogit(f"y ~ {rhs}", data=pd.DataFrame(rows)).fit(
            method="newton", maxiter=100, tol=1e-12, disp=0
        )

    y, x = [], []
    for g, cell in enumerate(counts):
        if design == "full":
            xrow = [1.0] + [float(g == h) for h in range(1, len(counts))]
        else:
            xrow = [1.0]
        for outcome, n in enumerate(cell):
            y.extend([outcome] * n)
            x.extend([xrow] * n)
    if container == "pandas":
        import pandas as pd

        cols = ["const"] + ([f"g{h}" for h in range(1, len(counts))] if design == "full" else [])
        y_arg = pd.Series(y, name="y")
        x_arg = pd.DataFrame(x, columns=cols)
    else:
        y_arg = np.asarray(y, dtype=float)
        x_arg = np.asarray(x, dtype=float)
    return sm.MNLogit(y_arg, x_arg).fit(method="newton", maxiter=100, tol=1e-12, disp=0)


def observed(p):
    import numpy as np

    res = _fit(p)
    rows = p["rows"]
    method = p["method"]
    if method == "t_test":
        tt = res.t_test(rows, use_t=p.get("use_t", False))
        return float(np.asarray(tt.tvalue).ravel()[0])
    if method == "f_test":
        ft = res.f_test(rows)
        return float(np.asarray(ft.statistic).ravel()[0])
    wt = res.wald_test(rows, use_f=p.get("use_f", False), scalar=True)
    return float(np.asarray(wt.statistic).ravel()[0])


def _solve(A, b):
    # Gaussian elimination with partial pivoting for small SPD matrix A.
    n = len(b)
    M = [list(map(float, A[i])) + [float(b[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= d
        for r in range(n):
            if r != col:
                f = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= f * M[col][j]
    return [M[i][n] for i in range(n)]


def expected(p):
    counts = p["counts"]
    if p["design"] == "intercept":
        counts = [[sum(group[y] for group in counts) for y in range(len(counts[0]))]]
    k = len(counts)          # number of regressors (rows of params)
    m = len(counts[0]) - 1   # number of equations (cols of params)
    dim = k * m

    # Group log-odds mu[g][e] = log(c_{g, e+1} / c_{g, 0}).
    mu = [[math.log(counts[g][e + 1] / counts[g][0]) for e in range(m)] for g in range(k)]
    # F-ordered parameter vector: stacked by equation e = 0..m-1, group g = 0..k-1.
    beta = [0.0] * dim
    for e in range(m):
        beta[e * k] = mu[0][e]
        for g in range(1, k):
            beta[e * k + g] = mu[g][e] - mu[0][e]

    # Exact asymptotic covariance of beta in F order:
    # Cov(mu[g][e1], mu[g][e2]) = 1/c_{g,0} + (1/c_{g,e1+1} if e1 == e2 else 0).
    def cov_mu(g, e1, e2):
        return (1.0 / counts[g][0]) + (1.0 / counts[g][e1 + 1] if e1 == e2 else 0.0)

    def cov_beta(idx1, idx2):
        e1, g1 = divmod(idx1, k)
        e2, g2 = divmod(idx2, k)
        if g1 == 0 and g2 == 0:
            return cov_mu(0, e1, e2)
        if g1 == 0:
            return -cov_mu(0, e1, e2)
        if g2 == 0:
            return -cov_mu(0, e1, e2)
        if g1 == g2:
            return cov_mu(g1, e1, e2) + cov_mu(0, e1, e2)
        return cov_mu(0, e1, e2)

    R = p["rows"]
    q = len(R)
    Rb = [sum(row[j] * beta[j] for j in range(dim)) for row in R]
    # RVR = R @ V @ R.T
    V = [[cov_beta(i, j) for j in range(dim)] for i in range(dim)]
    RV = [[sum(R[r][i] * V[i][j] for i in range(dim)) for j in range(dim)] for r in range(q)]
    RVR = [[sum(RV[r][j] * R[s][j] for j in range(dim)) for s in range(q)] for r in range(q)]

    if p["method"] == "t_test":
        return Rb[0] / math.sqrt(RVR[0][0])
    sol = _solve(RVR, Rb)
    stat = sum(Rb[i] * sol[i] for i in range(q))
    if p["method"] == "f_test" or p.get("use_f"):
        stat /= float(q)
    return stat
