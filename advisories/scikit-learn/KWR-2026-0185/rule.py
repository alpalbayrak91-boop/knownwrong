import math
import random
import struct


def _q(val, dt):
    if dt == "float16":
        return struct.unpack("<e", struct.pack("<e", val))[0]
    if dt == "float32":
        return struct.unpack("<f", struct.pack("<f", val))[0]
    return float(val)


def _singular_ratio_stdlib(p):
    """Compute s_min / s_max of the actual quantized centered, weighted design matrix using stdlib only."""
    n, ratio = p["n"], p["ratio"]
    fi = p["fit_intercept"]
    xdt = p["dtype"]
    weights = [_q(1.0 + (i % 5) * 0.25, xdt) for i in range(n)] if p["weighted"] else None

    u1 = [math.sin(i * 1.1 + 0.3) for i in range(n)]
    u2 = [math.cos(i * 1.7 + 0.7) for i in range(n)]
    if fi:
        if weights is not None:
            ws = sum(weights)
            m1 = sum(w * v for w, v in zip(weights, u1)) / ws
            m2 = sum(w * v for w, v in zip(weights, u2)) / ws
        else:
            m1 = sum(u1) / n
            m2 = sum(u2) / n
        u1 = [v - m1 for v in u1]
        u2 = [v - m2 for v in u2]

    def wdot(a, b):
        if weights is not None:
            return sum(w * x * y for w, x, y in zip(weights, a, b))
        return sum(x * y for x, y in zip(a, b))

    n1 = math.sqrt(wdot(u1, u1))
    u1 = [v / n1 for v in u1]
    proj = wdot(u2, u1)
    u2 = [v - proj * u for v, u in zip(u2, u1)]
    n2 = math.sqrt(wdot(u2, u2))
    u2 = [v / n2 for v in u2]

    scale = math.sqrt(float(n))
    shift = 2.0 if fi else 0.0
    c0 = [_q(scale * (0.8 * u1[i] - 0.6 * ratio * u2[i]) + shift, xdt) for i in range(n)]
    c1 = [_q(scale * (0.6 * u1[i] + 0.8 * ratio * u2[i]) + shift, xdt) for i in range(n)]

    w = weights if weights is not None else [1.0] * n
    if fi:
        ws = sum(w)
        mc0 = sum(wi * v for wi, v in zip(w, c0)) / ws
        mc1 = sum(wi * v for wi, v in zip(w, c1)) / ws
        c0 = [v - mc0 for v in c0]
        c1 = [v - mc1 for v in c1]

    g00 = sum(wi * a * a for wi, a in zip(w, c0))
    g01 = sum(wi * a * b for wi, a, b in zip(w, c0, c1))
    g11 = sum(wi * b * b for wi, b in zip(w, c1))
    tr = g00 + g11
    det = max(0.0, g00 * g11 - g01 * g01)
    disc = math.sqrt(max(0.0, tr * tr - 4.0 * det))
    s_max = math.sqrt(max(1e-30, 0.5 * (tr + disc)))
    s_min = math.sqrt(max(0.0, 0.5 * (tr - disc)))
    return s_min / s_max


def sample(rng: random.Random):
    dtype = rng.choice(["float32", "float32", "float32", "float32", "float16", "float16", "float64", "int32", "list"])
    fi = rng.choice([True, False])
    sparse_flag = (dtype in ("float32", "float64")) and (rng.random() < 0.15)
    positive = (not sparse_flag) and (rng.random() < 0.15)
    weighted = rng.choice([False, True])
    y_2d = rng.choice([False, True])
    fn = rng.choice(["fit", "predict", "score"])
    if dtype in ("float32", "float16"):
        y_dtype = rng.choice([dtype, "float64"])
    else:
        y_dtype = "float64"

    wide = (not positive) and (dtype != "float16") and (rng.random() < 0.25)
    if dtype == "float16":
        dim = rng.choice([20, 35, 50, 65])
        ratio = rng.choice([1.8e-2, 2.4e-2, 2.4e-2, 0.12, 0.35])
        n, ncols = dim, 2
    else:
        dim = rng.choice([8, 40, 250, 1200, 2500, 3500, 5000])
        ratio = rng.choice([5e-5, 1.5e-4, 1.5e-4, 3.5e-4, 1.2e-3, 1e-2, 0.2]) if not sparse_flag else rng.choice([8e-5, 1.5e-4, 3.5e-4, 1e-2, 0.2])
        if wide:
            n = 3 if fi else 2
            ncols = dim
        else:
            n, ncols = dim, 2

    return {
        "n": n,
        "p": ncols,
        "ratio": ratio,
        "dtype": dtype,
        "y_dtype": y_dtype,
        "y_2d": y_2d,
        "fit_intercept": fi,
        "positive": positive,
        "sparse": sparse_flag,
        "weighted": weighted,
        "fn": fn,
    }


def applies(p):
    if p["sparse"] or p["positive"] or p["dtype"] not in ("float32", "float16"):
        return False
    eps = 1.1920929e-7 if p["dtype"] == "float32" else 0.0009765625
    cond_bug = max(p["n"], p["p"]) * eps
    if cond_bug <= 1e-6:
        return False
    sr = _singular_ratio_stdlib(p)
    return 1e-6 < sr < cond_bug


def workaround(p):
    import numpy as np
    from scipy import sparse
    from sklearn.linear_model import LinearRegression

    n, ncols, ratio = p["n"], p["p"], p["ratio"]
    fi = p["fit_intercept"]
    xdt_name = p["dtype"]
    ydt_name = p["y_dtype"]
    weights = [_q(1.0 + (i % 5) * 0.25, xdt_name) for i in range(n)] if p["weighted"] else None

    u1 = [math.sin(i * 1.1 + 0.3) for i in range(n)]
    u2 = [math.cos(i * 1.7 + 0.7) for i in range(n)]
    if fi:
        if weights is not None:
            ws = sum(weights)
            m1 = sum(w * v for w, v in zip(weights, u1)) / ws
            m2 = sum(w * v for w, v in zip(weights, u2)) / ws
        else:
            m1 = sum(u1) / n
            m2 = sum(u2) / n
        u1 = [v - m1 for v in u1]
        u2 = [v - m2 for v in u2]

    def wdot(a, b):
        if weights is not None:
            return sum(w * x * y for w, x, y in zip(weights, a, b))
        return sum(x * y for x, y in zip(a, b))

    n1 = math.sqrt(wdot(u1, u1))
    u1 = [v / n1 for v in u1]
    proj = wdot(u2, u1)
    u2 = [v - proj * u for v, u in zip(u2, u1)]
    n2 = math.sqrt(wdot(u2, u2))
    u2 = [v / n2 for v in u2]

    scale = math.sqrt(float(n))
    shift = 2.0 if fi else 0.0
    bias = 1.5 if fi else 0.0
    raw0 = [scale * (0.8 * u1[i] - 0.6 * ratio * u2[i]) + shift for i in range(n)]
    raw1 = [scale * (0.6 * u1[i] + 0.8 * ratio * u2[i]) + shift for i in range(n)]
    c0 = [_q(v, xdt_name) for v in raw0]
    c1 = [_q(v, xdt_name) for v in raw1]
    y1 = [_q(bias + 1.0 * raw0[i] + 2.0 * raw1[i], ydt_name) for i in range(n)]

    dt_map = {"float16": np.float16, "float32": np.float32, "float64": np.float64}
    xdt = dt_map[xdt_name]
    ydt = dt_map[ydt_name]

    X_orig = np.zeros((n, ncols), dtype=xdt)
    X_orig[:, 0] = np.asarray(c0, dtype=xdt)
    X_orig[:, 1] = np.asarray(c1, dtype=xdt)
    y1_orig = np.asarray(y1, dtype=ydt)
    if p["y_2d"]:
        y2_orig = np.asarray([_q(1.5 * v, ydt_name) for v in y1], dtype=ydt)
        y_orig = np.column_stack([y1_orig, y2_orig])
    else:
        y_orig = y1_orig
    sw = None if weights is None else np.asarray(weights, dtype=xdt).astype(np.float64)

    X64 = sparse.csr_matrix(X_orig.astype(np.float64)) if p["sparse"] else X_orig.astype(np.float64)
    y64 = y_orig.astype(np.float64)
    model = LinearRegression(fit_intercept=fi, positive=p["positive"]).fit(X64, y64, sample_weight=sw)

    xt = np.zeros((2, ncols), dtype=xdt).astype(np.float64)
    xt[0, 0], xt[0, 1] = _q(shift - 0.6, xdt_name), _q(shift + 0.8, xdt_name)
    xt[1, 0], xt[1, 1] = _q(shift + 0.6, xdt_name), _q(shift - 0.8, xdt_name)
    yt1 = np.asarray([bias + 1.0 * xt[0, 0] + 2.0 * xt[0, 1], bias + 1.0 * xt[1, 0] + 2.0 * xt[1, 1]], dtype=np.float64)
    yt = np.column_stack([yt1, 1.5 * yt1]) if p["y_2d"] else yt1

    if p["fn"] == "predict":
        pred = model.predict(xt)
        return [float(pred[0, 0]) if p["y_2d"] else float(pred[0])]
    if p["fn"] == "score":
        return [float(model.score(xt, yt))]
    c = model.coef_[0] if p["y_2d"] else model.coef_
    return [float(c[0]), float(c[1])]
