"""Condition and workaround rule for KWR-2026-0309."""
import math


def sample(rng):
    n = rng.randint(30, 65)
    regime = rng.choice(("osc", "coint", "rw", "offset", "small"))
    scale = 1e-4 if regime == "small" else 1.0
    offset = rng.uniform(100.0, 400.0) if regime == "offset" else 0.0
    rows = []
    x = offset
    y = offset
    if regime == "osc":
        a1 = rng.uniform(0.15, 0.55)
        a2 = rng.uniform(-0.45, 0.35)
        c12 = rng.uniform(-0.5, 0.5)
        f1 = rng.uniform(0.6, 1.5)
        f2 = rng.uniform(0.5, 1.3)
        p1 = rng.uniform(0.0, 2.0)
        p2 = rng.uniform(0.0, 2.0)
        for t in range(n):
            x = a1 * x + math.sin(f1 * t + p1) + 0.3 * math.cos(0.41 * t + p2) + rng.gauss(0.0, 0.25)
            y = a2 * y + c12 * x + math.cos(f2 * t + p2) - 0.25 * math.sin(0.37 * t + p1) + rng.gauss(0.0, 0.25)
            rows.append([round(x, 6), round(y, 6)])
    else:
        beta = rng.uniform(0.5, 2.0)
        drift = rng.uniform(-0.15, 0.15) * scale
        for _ in range(n):
            ex = rng.gauss(0.0, 1.0) * scale
            ey = rng.gauss(0.0, 1.0) * scale
            if regime == "coint":
                x = x + drift + ex
                y = beta * x + 0.3 * (y - beta * x) + ey
            elif regime == "rw":
                x = x + drift + ex
                y = y - drift + ey
            else:
                x = x + ex
                y = 0.5 * y + 0.4 * x + ey
            rows.append([x, y])
    det_order = rng.choice((-1, 0, 1))
    k_ar_diff = rng.choice((0, 0, 1, 2, 3))
    return {"data": rows, "k_ar_diff": k_ar_diff, "det_order": det_order}


def applies(p):
    return p["k_ar_diff"] == 0


def workaround(p):
    import numpy as np
    from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

    data = np.asarray(p["data"], dtype=float)
    det_order = p["det_order"]
    k_ar_diff = p["k_ar_diff"]
    if k_ar_diff >= 1:
        return float(coint_johansen(data, det_order, k_ar_diff).lr1[0])
    if det_order in (-1, 0):
        det = "n" if det_order == -1 else "co"
        neqs = data.shape[1]
        llf0 = VECM(data, k_ar_diff=0, coint_rank=0, deterministic=det).fit().llf
        llfn = VECM(data, k_ar_diff=0, coint_rank=neqs, deterministic=det).fit().llf
        return float(2.0 * (llfn - llf0))
    # det_order == 1 has no VECM equivalent; detrend endog linearly, then demean dy and y_{t-1}.
    t = np.arange(len(data), dtype=float)
    X = np.column_stack([np.ones_like(t), t])
    endog = data - X @ np.linalg.lstsq(X, data, rcond=None)[0]
    dy = np.diff(endog, axis=0)
    lx = endog[:-1]
    r0 = dy - dy.mean(axis=0)
    r1 = lx - lx.mean(axis=0)
    s00 = r0.T @ r0
    s11 = r1.T @ r1
    s10 = r1.T @ r0
    s01 = r0.T @ r1
    mat = np.linalg.solve(s11, s10) @ np.linalg.solve(s00, s01)
    eigvals = np.linalg.eigvals(mat).real
    return float(-len(dy) * np.sum(np.log1p(-eigvals)))
