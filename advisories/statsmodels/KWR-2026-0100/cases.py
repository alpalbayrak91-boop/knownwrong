"""MixedLM.get_fe_params corrupts fixed effects along degenerate random-effect directions
when any eigenvalue of cov_re or any entry of vcomp is below tol (default 1e-10)."""
import math


def cases():
    # 6 subjects x 2 conditions; grp is constant within subject, cond varies within subject.
    y = []
    for s in range(6):
        g = s % 2
        for k in range(2):
            y.append(10.0 + 5.0 * g + 2.0 * k + 0.1 * ((s * 7 + k * 3) % 5 - 2))
    base = {"y": y, "n_subj": 6, "n_cond": 2, "mode": "1x1", "tol": 1e-10}
    return [
        ("1x1 var_re = 0.0", True, dict(base, cov_re=[[0.0]])),
        ("1x1 var_re = 1e-12", True, dict(base, cov_re=[[1e-12]])),
        ("1x1 var_re = 9.9e-11", True, dict(base, cov_re=[[9.9e-11]])),
        ("1x1 custom tol=1e-6, var_re=1e-8", True, dict(base, cov_re=[[1e-8]], tol=1e-6)),
        ("2x2 partial singular (int=0, slope=1)", True, dict(base, mode="2x2", cov_re=[[0.0, 0.0], [0.0, 1.0]])),
        ("2x2 partial singular (int=1, slope=0)", True, dict(base, mode="2x2", cov_re=[[1.0, 0.0], [0.0, 0.0]])),
        ("2x2 correlated rank-1 ([[1, 1], [1, 1]])", True, dict(base, mode="2x2", cov_re=[[1.0, 1.0], [1.0, 1.0]])),
        ("vcomp entry 0.0 below tol", True, dict(base, mode="vcomp", cov_re=[[1.0]], vcomp=[0.0])),
        ("1x1 var_re = 1e-10 (at tol)", False, dict(base, cov_re=[[1e-10]])),
        ("1x1 var_re = 1e-9", False, dict(base, cov_re=[[1e-9]])),
        ("1x1 var_re = 1.0", False, dict(base, cov_re=[[1.0]])),
        ("2x2 correlated full rank ([[1, 0.4], [0.4, 1]])", False, dict(base, mode="2x2", cov_re=[[1.0, 0.4], [0.4, 1.0]])),
        ("vcomp entry 0.5 above tol", False, dict(base, mode="vcomp", cov_re=[[1.0]], vcomp=[0.5])),
    ]


def _make_design(p):
    n_subj, n_cond = p["n_subj"], p["n_cond"]
    groups, X, y = [], [], list(p["y"])
    for s in range(n_subj):
        g = float(s % 2)
        for k in range(n_cond):
            groups.append(s)
            X.append([1.0, g, float(k)])
    return groups, X, y


def observed(p):
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from statsmodels.regression.mixed_linear_model import MixedLM

    groups, X, y = _make_design(p)
    mode = p.get("mode", "1x1")
    tol = p.get("tol", 1e-10)
    if mode == "vcomp":
        n_cond = p["n_cond"]
        subgrp = [k % 2 for _ in range(p["n_subj"]) for k in range(n_cond)]
        df = pd.DataFrame({
            "subj": groups,
            "grp": [row[1] for row in X],
            "cond": [row[2] for row in X],
            "sub": subgrp,
            "y": y,
        })
        model = smf.mixedlm("y ~ grp + cond", df, groups=df["subj"], re_formula="1", vc_formula={"sub": "0 + C(sub)"})
        fe, _ = model.get_fe_params(np.array(p["cov_re"], dtype=float), np.array(p["vcomp"], dtype=float), tol=tol)
    elif mode == "2x2":
        X_arr = np.array(X, dtype=float)
        Z_arr = np.column_stack([np.ones(len(y)), X_arr[:, 2]])
        model = MixedLM(np.array(y, dtype=float), X_arr, groups=np.array(groups), exog_re=Z_arr)
        fe, _ = model.get_fe_params(np.array(p["cov_re"], dtype=float), np.array([]), tol=tol)
    else:
        df = pd.DataFrame({
            "subj": groups,
            "grp": [row[1] for row in X],
            "cond": [row[2] for row in X],
            "y": y,
        })
        if p.get("api") == "array":
            model = MixedLM(np.array(y, dtype=float), np.array(X, dtype=float), groups=np.array(groups))
        else:
            model = smf.mixedlm("y ~ grp + cond", df, groups=df["subj"])
        fe, _ = model.get_fe_params(np.array(p["cov_re"], dtype=float), np.array([]), tol=tol)
    return [float(v) for v in fe]


def _clean_cov2x2(cov, tol):
    a, b, c = float(cov[0][0]), float(cov[0][1]), float(cov[1][1])
    if abs(b) == 0.0:
        return [[a if a >= tol else 0.0, 0.0], [0.0, c if c >= tol else 0.0]]
    tr = a + c
    disc = math.hypot(a - c, 2.0 * b)
    l1, l2 = 0.5 * (tr - disc), 0.5 * (tr + disc)
    if abs(l2 - a) >= abs(l2 - c):
        vx, vy = b, l2 - a
    else:
        vx, vy = l2 - c, b
    norm = math.hypot(vx, vy)
    u2x, u2y = vx / norm, vy / norm
    u1x, u1y = -u2y, u2x
    w1 = l1 if l1 >= tol else 0.0
    w2 = l2 if l2 >= tol else 0.0
    return [
        [w1 * u1x * u1x + w2 * u2x * u2x, w1 * u1x * u1y + w2 * u2x * u2y],
        [w1 * u1y * u1x + w2 * u2y * u2x, w1 * u1y * u1y + w2 * u2y * u2y],
    ]


def _solve(A, b):
    k = len(b)
    A = [row[:] for row in A]
    b = list(b)
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(A[r][col]))
        A[col], A[piv] = A[piv], A[col]
        b[col], b[piv] = b[piv], b[col]
        for r in range(col + 1, k):
            f = A[r][col] / A[col][col]
            for c in range(col, k):
                A[r][c] -= f * A[col][c]
            b[r] -= f * b[col]
    x = [0.0] * k
    for r in range(k - 1, -1, -1):
        x[r] = (b[r] - sum(A[r][c] * x[c] for c in range(r + 1, k))) / A[r][r]
    return x


def _inv_matrix(M):
    m = len(M)
    aug = [M[i][:] + [1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        aug[col] = [v / div for v in aug[col]]
        for r in range(m):
            if r != col:
                f = aug[r][col]
                aug[r] = [aug[r][c] - f * aug[col][c] for c in range(2 * m)]
    return [row[m:] for row in aug]


def expected(p):
    groups, X, y = _make_design(p)
    n_subj, n_cond = p["n_subj"], p["n_cond"]
    mode = p.get("mode", "1x1")
    tol = p.get("tol", 1e-10)
    cov_re = p["cov_re"]
    vcomp = p.get("vcomp", [])
    k = 3
    XtVinvX = [[0.0] * k for _ in range(k)]
    XtVinvy = [0.0] * k
    c2 = _clean_cov2x2(cov_re, tol) if mode == "2x2" else None

    for s in range(n_subj):
        start = s * n_cond
        Xg = X[start:start + n_cond]
        yg = y[start:start + n_cond]
        Vg = [[1.0 if i == j else 0.0 for j in range(n_cond)] for i in range(n_cond)]
        if mode == "2x2":
            for i in range(n_cond):
                zi0, zi1 = 1.0, Xg[i][2]
                for j in range(n_cond):
                    zj0, zj1 = 1.0, Xg[j][2]
                    Vg[i][j] += (
                        zi0 * (c2[0][0] * zj0 + c2[0][1] * zj1)
                        + zi1 * (c2[1][0] * zj0 + c2[1][1] * zj1)
                    )
        else:
            d0 = cov_re[0][0] if cov_re[0][0] >= tol else 0.0
            for i in range(n_cond):
                for j in range(n_cond):
                    Vg[i][j] += d0
        if mode == "vcomp" and vcomp and vcomp[0] >= tol:
            vv = vcomp[0]
            for i in range(n_cond):
                for j in range(n_cond):
                    if (i % 2) == (j % 2):
                        Vg[i][j] += vv
        Vinv = _inv_matrix(Vg)
        for a in range(k):
            for b in range(k):
                XtVinvX[a][b] += sum(Xg[i][a] * Vinv[i][j] * Xg[j][b] for i in range(n_cond) for j in range(n_cond))
            XtVinvy[a] += sum(Xg[i][a] * Vinv[i][j] * yg[j] for i in range(n_cond) for j in range(n_cond))
    return _solve(XtVinvX, XtVinvy)
