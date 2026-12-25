"""LinearRegression on dense float32 or float16 X truncates singular directions when max(X.shape) * eps > tol."""
import math
import struct


def cases():
    return [
        ("float32 tall n=4000, fit_intercept=False, coef_", True, {
            "n": 4000, "p": 2, "ratio": 3e-4, "dtype": "float32", "y_dtype": "float32",
            "y_2d": False, "fit_intercept": False, "positive": False, "sparse": False,
            "weighted": False, "fn": "fit",
        }),
        ("float32 tall n=4000, default fit_intercept=True, weighted predict", True, {
            "n": 4000, "p": 2, "ratio": 3e-4, "dtype": "float32", "y_dtype": "float64",
            "y_2d": True, "fit_intercept": True, "positive": False, "sparse": False,
            "weighted": True, "fn": "predict",
        }),
        ("float32 wide n=3, p=4000, fit_intercept=True, score", True, {
            "n": 3, "p": 4000, "ratio": 3e-4, "dtype": "float32", "y_dtype": "float32",
            "y_2d": False, "fit_intercept": True, "positive": False, "sparse": False,
            "weighted": False, "fn": "score",
        }),
        ("float16 n=40, ratio=2e-2, fit_intercept=False, coef_", True, {
            "n": 40, "p": 2, "ratio": 2e-2, "dtype": "float16", "y_dtype": "float16",
            "y_2d": False, "fit_intercept": False, "positive": False, "sparse": False,
            "weighted": False, "fn": "fit",
        }),
        ("float64 n=4000, ratio=3e-4", False, {
            "n": 4000, "p": 2, "ratio": 3e-4, "dtype": "float64", "y_dtype": "float64",
            "y_2d": False, "fit_intercept": True, "positive": False, "sparse": False,
            "weighted": True, "fn": "fit",
        }),
        ("float32 n=400, ratio=3e-4 above max(X.shape)*eps32", False, {
            "n": 400, "p": 2, "ratio": 3e-4, "dtype": "float32", "y_dtype": "float32",
            "y_2d": False, "fit_intercept": True, "positive": False, "sparse": False,
            "weighted": False, "fn": "fit",
        }),
        ("float32 n=4000, ratio=3e-4, positive=True uses NNLS", False, {
            "n": 4000, "p": 2, "ratio": 3e-4, "dtype": "float32", "y_dtype": "float32",
            "y_2d": False, "fit_intercept": False, "positive": True, "sparse": False,
            "weighted": False, "fn": "fit",
        }),
        ("float32 n=4000, ratio=3e-4, sparse CSR uses lsqr(tol=1e-6)", False, {
            "n": 4000, "p": 2, "ratio": 3e-4, "dtype": "float32", "y_dtype": "float32",
            "y_2d": False, "fit_intercept": False, "positive": False, "sparse": True,
            "weighted": False, "fn": "fit",
        }),
    ]


def _q(val, dt):
    if dt == "float16":
        return struct.unpack("<e", struct.pack("<e", val))[0]
    if dt == "float32":
        return struct.unpack("<f", struct.pack("<f", val))[0]
    return float(val)


def _raw_system(p):
    """Build deterministic rank-2 system in pure Python stdlib with exact IEEE quantization."""
    n, ratio = p["n"], p["ratio"]
    fi = p["fit_intercept"]
    xdt = p["dtype"]
    ydt = p.get("y_dtype", xdt)
    sw_dt = "float64" if xdt in ("int32", "list", "float64") else xdt
    weights = [_q(1.0 + (i % 5) * 0.25, sw_dt) for i in range(n)] if p.get("weighted") else None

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
    if xdt == "int32":
        c0 = [float(int(round(v * 100000.0))) for v in raw0]
        c1 = [float(int(round(v * 100000.0))) for v in raw1]
        y1 = [_q(bias + 1.0 * c0[i] + 2.0 * c1[i], ydt) for i in range(n)]
    else:
        c0 = [_q(v, xdt) for v in raw0]
        c1 = [_q(v, xdt) for v in raw1]
        y1 = [_q(bias + 1.0 * raw0[i] + 2.0 * raw1[i], ydt) for i in range(n)]
    return c0, c1, y1, weights, shift, bias


def _build_numpy(p):
    import numpy as np
    from scipy import sparse

    c0, c1, y1, weights, shift, bias = _raw_system(p)
    dt_map = {"float16": np.float16, "float32": np.float32, "float64": np.float64, "int32": np.int32}
    xdt = dt_map.get(p["dtype"], np.float64)
    ydt = dt_map.get(p.get("y_dtype", p["dtype"]), np.float64)

    n, ncols = p["n"], p["p"]
    X = np.zeros((n, ncols), dtype=xdt)
    X[:, 0] = np.asarray(c0, dtype=xdt)
    X[:, 1] = np.asarray(c1, dtype=xdt)
    y1_arr = np.asarray(y1, dtype=ydt)
    if p.get("y_2d"):
        y2_arr = np.asarray([_q(1.5 * v, p.get("y_dtype", p["dtype"])) for v in y1], dtype=ydt)
        y = np.column_stack([y1_arr, y2_arr])
    else:
        y = y1_arr

    sw_dt = np.float64 if p["dtype"] in ("int32", "list", "float64") else xdt
    sw = None if weights is None else np.asarray(weights, dtype=sw_dt)
    if p.get("sparse"):
        X_in = sparse.csr_matrix(X)
    elif p["dtype"] == "list":
        X_in = X.tolist()
    else:
        X_in = X

    xt_dt = np.float64 if p["dtype"] in ("int32", "list", "float64") else xdt
    xt = np.zeros((2, ncols), dtype=xt_dt)
    step = 100000.0 if p["dtype"] == "int32" else 1.0
    s_val = shift * step
    xt[0, 0] = _q(s_val - 0.6 * step, p["dtype"]) if p["dtype"] != "int32" else s_val - 0.6 * step
    xt[0, 1] = _q(s_val + 0.8 * step, p["dtype"]) if p["dtype"] != "int32" else s_val + 0.8 * step
    xt[1, 0] = _q(s_val + 0.6 * step, p["dtype"]) if p["dtype"] != "int32" else s_val + 0.6 * step
    xt[1, 1] = _q(s_val - 0.8 * step, p["dtype"]) if p["dtype"] != "int32" else s_val - 0.8 * step
    yt1 = np.asarray([bias + 1.0 * float(xt[0, 0]) + 2.0 * float(xt[0, 1]),
                      bias + 1.0 * float(xt[1, 0]) + 2.0 * float(xt[1, 1])], dtype=np.float64)
    yt = np.column_stack([yt1, 1.5 * yt1]) if p.get("y_2d") else yt1
    return X_in, y, sw, xt, yt


def observed(p):
    from sklearn.linear_model import LinearRegression

    X_in, y, sw, xt, yt = _build_numpy(p)
    model = LinearRegression(fit_intercept=p["fit_intercept"], positive=p["positive"]).fit(X_in, y, sample_weight=sw)
    fn = p.get("fn", "fit")
    if fn == "predict":
        pred = model.predict(xt)
        val = float(pred[0, 0]) if p.get("y_2d") else float(pred[0])
        scale = 100000.0 if p["dtype"] == "int32" else 1.0
        return [val / scale]
    if fn == "score":
        return [float(model.score(xt, yt))]
    c = model.coef_[0] if p.get("y_2d") else model.coef_
    return [float(c[0]), float(c[1])]


def expected(p):
    c0, c1, y1, weights, shift, _ = _raw_system(p)
    n = len(y1)
    w = weights if weights is not None else [1.0] * n
    if p["fit_intercept"]:
        ws = sum(w)
        m0 = sum(wi * v for wi, v in zip(w, c0)) / ws
        m1 = sum(wi * v for wi, v in zip(w, c1)) / ws
        my = sum(wi * v for wi, v in zip(w, y1)) / ws
        x0 = [v - m0 for v in c0]
        x1 = [v - m1 for v in c1]
        yc = [v - my for v in y1]
    else:
        m0 = m1 = my = 0.0
        x0, x1, yc = c0, c1, y1
    s00 = sum(wi * a * a for wi, a in zip(w, x0))
    s01 = sum(wi * a * b for wi, a, b in zip(w, x0, x1))
    s11 = sum(wi * b * b for wi, b in zip(w, x1))
    s0y = sum(wi * a * c for wi, a, c in zip(w, x0, yc))
    s1y = sum(wi * b * c for wi, b, c in zip(w, x1, yc))
    det = s00 * s11 - s01 * s01
    b0 = (s11 * s0y - s01 * s1y) / det
    b1 = (s00 * s1y - s01 * s0y) / det
    ic = (my - b0 * m0 - b1 * m1) if p["fit_intercept"] else 0.0

    fn = p.get("fn", "fit")
    step = 100000.0 if p["dtype"] == "int32" else 1.0
    s_val = shift * step
    xt00 = _q(s_val - 0.6 * step, p["dtype"]) if p["dtype"] != "int32" else s_val - 0.6 * step
    xt01 = _q(s_val + 0.8 * step, p["dtype"]) if p["dtype"] != "int32" else s_val + 0.8 * step
    xt10 = _q(s_val + 0.6 * step, p["dtype"]) if p["dtype"] != "int32" else s_val + 0.6 * step
    xt11 = _q(s_val - 0.8 * step, p["dtype"]) if p["dtype"] != "int32" else s_val - 0.8 * step

    if fn == "predict":
        return [(ic + b0 * xt00 + b1 * xt01) / step]
    if fn == "score":
        bias = 1.5 if p["fit_intercept"] else 0.0
        yt0 = bias + 1.0 * xt00 + 2.0 * xt01
        yt1 = bias + 1.0 * xt10 + 2.0 * xt11
        pr0 = ic + b0 * xt00 + b1 * xt01
        pr1 = ic + b0 * xt10 + b1 * xt11
        ym = 0.5 * (yt0 + yt1)
        ss_res = (yt0 - pr0) ** 2 + (yt1 - pr1) ** 2
        ss_tot = (yt0 - ym) ** 2 + (yt1 - ym) ** 2
        return [1.0 - ss_res / ss_tot]
    return [b0, b1]


def same(a, b):
    return all(abs(x - y) <= 2.5e-2 * max(1.0, abs(y)) for x, y in zip(a, b))
