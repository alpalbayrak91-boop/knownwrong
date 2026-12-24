"""QuantileTransformer and quantile_transform fit zero quantiles when sparse nonzero subsampling is empty."""


def cases():
    return [
        ("CSC, fit, positive two-level column", True,
         {"n_rows": 120, "nnz": [4, 11], "lows": [2.0, 5.0], "highs": [4.0, 9.0],
          "subsample": 10, "ignore": True, "fmt": "csc", "dtype": "float64", "fn": "fit"}),
        ("CSR, fit_transform, negative column", True,
         {"n_rows": 150, "nnz": [5, 12], "lows": [-8.0, -20.0], "highs": [-3.0, -10.0],
          "subsample": 10, "ignore": True, "fmt": "csr", "dtype": "float32", "fn": "fit_transform"}),
        ("COO, quantile_transform, three columns", True,
         {"n_rows": 400, "nnz": [6, 15, 8], "lows": [1.0, 3.0, 6.0], "highs": [2.0, 7.0, 8.0],
          "subsample": 12, "ignore": True, "fmt": "coo", "dtype": "float64", "fn": "quantile_transform"}),
        ("nnz equals subsample", False,
         {"n_rows": 120, "nnz": [4, 10], "lows": [2.0, 5.0], "highs": [4.0, 9.0],
          "subsample": 10, "ignore": True, "fmt": "csc", "dtype": "float64", "fn": "fit"}),
        ("n_rows equals subsample * nnz (nonempty subsample)", False,
         {"n_rows": 110, "nnz": [4, 11], "lows": [2.0, 7.0], "highs": [2.0, 7.0],
          "subsample": 10, "ignore": True, "fmt": "csr", "dtype": "float64", "fn": "fit"}),
        ("implicit zeros retained", False,
         {"n_rows": 150, "nnz": [4, 11], "lows": [2.0, 7.0], "highs": [2.0, 7.0],
          "subsample": 10, "ignore": False, "fmt": "csc", "dtype": "float64", "fn": "fit_transform"}),
    ]


def _matrix(p):
    import numpy as np
    from scipy import sparse

    rows, cols, data = [], [], []
    lows = p["lows"]
    highs = p["highs"]
    for j, (count, lo, hi) in enumerate(zip(p["nnz"], lows, highs)):
        c_lo = count // 2
        c_hi = count - c_lo
        rows.extend(range(count))
        cols.extend([j] * count)
        data.extend([float(lo)] * c_lo + [float(hi)] * c_hi)
    dt = np.float32 if p.get("dtype", "float64") == "float32" else np.float64
    m = sparse.csc_matrix((np.array(data, dtype=dt), (rows, cols)), shape=(p["n_rows"], len(p["nnz"])))
    fmt = p.get("fmt", "csc")
    if fmt == "csr":
        return m.tocsr()
    if fmt == "coo":
        return m.tocoo()
    return m


def observed(p):
    from sklearn.preprocessing import QuantileTransformer, quantile_transform

    m = _matrix(p)
    fn = p.get("fn", "fit")
    n_q = min(5, p["subsample"])
    if fn == "quantile_transform":
        out = quantile_transform(
            m,
            n_quantiles=n_q,
            subsample=p["subsample"],
            ignore_implicit_zeros=p["ignore"],
            random_state=0,
            copy=True,
        ).tocsc()
        return [[round(float(out[0, j]), 6), round(float(out[p["nnz"][j] - 1, j]), 6)]
                for j in range(len(p["nnz"]))]

    qt = QuantileTransformer(
        n_quantiles=n_q,
        subsample=p["subsample"],
        ignore_implicit_zeros=p["ignore"],
        random_state=0,
    )
    if fn == "fit_transform":
        out = qt.fit_transform(m).tocsc()
        return [[round(float(out[0, j]), 6), round(float(out[p["nnz"][j] - 1, j]), 6)]
                for j in range(len(p["nnz"]))]
    if fn == "transform":
        qt.fit(m)
        out = qt.transform(m).tocsc()
        return [[round(float(out[0, j]), 6), round(float(out[p["nnz"][j] - 1, j]), 6)]
                for j in range(len(p["nnz"]))]
    qt.fit(m)
    return [[round(float(qt.quantiles_[0, j]), 5), round(float(qt.quantiles_[-1, j]), 5)]
            for j in range(len(p["nnz"]))]


def _interp_uniform(x, q_min, q_max):
    if q_min == q_max:
        if x < q_min:
            return 0.0
        if x > q_max:
            return 1.0
        return 0.0
    if x <= q_min:
        return 0.0
    if x >= q_max:
        return 1.0
    return 0.5


def expected(p):
    fn = p.get("fn", "fit")
    out = []
    for count, lo, hi in zip(p["nnz"], p["lows"], p["highs"]):
        lo_f, hi_f = float(lo), float(hi)
        if p["ignore"]:
            q_min, q_max = lo_f, hi_f
        else:
            if count > p["subsample"] and (p["subsample"] * count) // p["n_rows"] == 0:
                q_min, q_max = 0.0, 0.0
            elif p["n_rows"] > count:
                q_min, q_max = 0.0, hi_f
            else:
                q_min, q_max = lo_f, hi_f
        if fn == "fit":
            out.append([round(q_min, 5), round(q_max, 5)])
        else:
            out.append([_interp_uniform(lo_f, q_min, q_max), _interp_uniform(hi_f, q_min, q_max)])
    return out
