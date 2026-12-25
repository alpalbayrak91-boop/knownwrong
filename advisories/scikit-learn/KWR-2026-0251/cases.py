"""QuantileTransformer and quantile_transform undersample or zero out sparse columns when ignore_implicit_zeros=True."""


def cases():
    return [
        ("CSC, fit, zero-subsample collapse (n_rows > subsample * nnz)", True,
         {"n_rows": 120, "nnz": [4, 11], "lows": [2.0, 5.0], "highs": [4.0, 9.0],
          "subsample": 10, "ignore": True, "fmt": "csc", "dtype": "float64", "fn": "fit"}),
        ("CSR, fit_transform, negative column zero collapse", True,
         {"n_rows": 150, "nnz": [5, 12], "lows": [-8.0, -20.0], "highs": [-3.0, -10.0],
          "subsample": 10, "ignore": True, "fmt": "csr", "dtype": "float32", "fn": "fit_transform"}),
        ("COO, quantile_transform, undersampled to 1 value (n_rows <= subsample * nnz)", True,
         {"n_rows": 200, "nnz": [6, 18, 8], "lows": [1.0, 3.0, 6.0], "highs": [2.0, 7.0, 8.0],
          "subsample": 14, "ignore": True, "fmt": "coo", "dtype": "float64", "fn": "quantile_transform"}),
        ("nnz equals subsample", False,
         {"n_rows": 120, "nnz": [4, 10], "lows": [2.0, 5.0], "highs": [4.0, 9.0],
          "subsample": 10, "ignore": True, "fmt": "csc", "dtype": "float64", "fn": "fit"}),
        ("dense column inside sparse matrix (nnz equals n_rows)", False,
         {"n_rows": 18, "nnz": [4, 18], "lows": [2.0, 5.0], "highs": [4.0, 9.0],
          "subsample": 14, "ignore": True, "fmt": "csr", "dtype": "float64", "fn": "fit"}),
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


def _quantile_sorted(vals, q):
    idx = q * (len(vals) - 1)
    lo_i = int(idx)
    hi_i = min(len(vals) - 1, lo_i + 1)
    frac = idx - lo_i
    return vals[lo_i] * (1.0 - frac) + vals[hi_i] * frac


def _transform_val(x, quants):
    n_q = len(quants)
    refs = [i / (n_q - 1) for i in range(n_q)]
    if quants[0] == quants[-1]:
        if x < quants[0]:
            return 0.0
        if x > quants[-1]:
            return 1.0
        return 0.0
    if x <= quants[0]:
        return 0.0
    if x >= quants[-1]:
        return 1.0
    lo_k = 0
    while lo_k + 1 < n_q and quants[lo_k + 1] < x:
        lo_k += 1
    hi_k = n_q - 1
    while hi_k - 1 >= 0 and quants[hi_k - 1] > x:
        hi_k -= 1
    if quants[lo_k] == x and quants[hi_k] == x:
        return round(0.5 * (refs[lo_k] + refs[hi_k]), 6)
    span = quants[lo_k + 1] - quants[lo_k]
    val = refs[lo_k] + (x - quants[lo_k]) / span * (refs[lo_k + 1] - refs[lo_k])
    return round(val, 6)


def expected(p):
    fn = p.get("fn", "fit")
    n_q = min(5, p["subsample"])
    refs = [i / (n_q - 1) for i in range(n_q)]
    out = []
    for count, lo, hi in zip(p["nnz"], p["lows"], p["highs"]):
        lo_f, hi_f = float(lo), float(hi)
        c_lo = count // 2
        c_hi = count - c_lo
        if p["ignore"]:
            vals = sorted([lo_f] * c_lo + [hi_f] * c_hi)
            quants = [_quantile_sorted(vals, r) for r in refs]
        else:
            if count > p["subsample"] and (p["subsample"] * count) // p["n_rows"] == 0:
                quants = [0.0] * n_q
            else:
                n_zero = p["n_rows"] - count
                vals = sorted([0.0] * n_zero + [lo_f] * c_lo + [hi_f] * c_hi)
                quants = [_quantile_sorted(vals, r) for r in refs]
        if fn == "fit":
            out.append([round(quants[0], 5), round(quants[-1], 5)])
        else:
            out.append([_transform_val(lo_f, quants), _transform_val(hi_f, quants)])
    return out


def same(a, b):
    return len(a) == len(b) and all(
        abs(x - y) <= 1e-4 * max(1.0, abs(y)) for row_a, row_b in zip(a, b) for x, y in zip(row_a, row_b)
    )
