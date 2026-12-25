import random


def sample(rng: random.Random):
    fmt = rng.choice(["csc", "csr", "coo"])
    dtype = rng.choice(["float64", "float32"])
    fn = rng.choice(["fit", "fit_transform", "transform", "quantile_transform"])
    n_cols = rng.randint(1, 3)
    subsample = rng.choice([12, 14, 16, 20])
    mode = rng.choice([
        "zero_collapse",
        "undersample_1",
        "straddle_zero",
        "no_subsample",
        "full_column",
        "all_zero_stored",
        "ignore_false",
    ])

    lows, highs = [], []
    if mode in ("zero_collapse", "straddle_zero"):
        ignore = True
        nnz = [rng.randint(subsample + 2, subsample + 8) for _ in range(n_cols)]
        if n_cols > 1 and rng.random() < 0.5:
            nnz[0] = rng.randint(2, subsample)
        n_rows = subsample * max(nnz) + rng.randint(1, 60)
    elif mode == "undersample_1":
        ignore = True
        c_hi = subsample + rng.randint(2, 6)
        prod = subsample * c_hi
        n_rows = rng.randint(prod // 2 + 1, prod)
        nnz = [c_hi] + [rng.randint(2, subsample) for _ in range(n_cols - 1)]
        rng.shuffle(nnz)
    elif mode == "no_subsample":
        ignore = True
        nnz = [rng.randint(2, subsample) for _ in range(n_cols)]
        n_rows = max(nnz) + rng.randint(10, 160)
    elif mode == "full_column":
        ignore = True
        n_rows = subsample + rng.randint(2, 8)
        nnz = [n_rows] + [rng.randint(2, subsample) for _ in range(n_cols - 1)]
        rng.shuffle(nnz)
    elif mode == "all_zero_stored":
        ignore = True
        nnz = [subsample + rng.randint(2, 6) for _ in range(n_cols)]
        n_rows = subsample * max(nnz) + rng.randint(5, 40)
        lows = [0.0] * n_cols
        highs = [0.0] * n_cols
    else:
        ignore = False
        nnz = [rng.randint(2, subsample) for _ in range(n_cols)]
        n_rows = max(nnz) + rng.randint(20, 140)

    if not lows:
        for _ in range(n_cols):
            if mode == "straddle_zero":
                lo = round(rng.uniform(-25.0, -2.0), 2)
                hi = round(rng.uniform(2.0, 25.0), 2)
            elif not ignore:
                lo = round(rng.uniform(1.0, 12.0), 2)
                hi = round(lo + rng.uniform(1.5, 15.0), 2)
            else:
                lo = round(rng.uniform(-30.0, 25.0), 2)
                hi = round(lo + rng.uniform(1.5, 20.0), 2)
            lows.append(lo)
            highs.append(hi)

    return {
        "n_rows": n_rows,
        "nnz": nnz,
        "lows": lows,
        "highs": highs,
        "subsample": subsample,
        "ignore": ignore,
        "fmt": fmt,
        "dtype": dtype,
        "fn": fn,
    }


def applies(p):
    if not p["ignore"]:
        return False
    return any(
        p["subsample"] < count < p["n_rows"] and (lo != 0.0 or hi != 0.0)
        for count, lo, hi in zip(p["nnz"], p["lows"], p["highs"])
    )


def workaround(p):
    import numpy as np
    from scipy import sparse
    from sklearn.preprocessing import QuantileTransformer, quantile_transform

    rows, cols, data = [], [], []
    for j, (count, lo, hi) in enumerate(zip(p["nnz"], p["lows"], p["highs"])):
        c_lo = count // 2
        rows.extend(range(count))
        cols.extend([j] * count)
        data.extend([float(lo)] * c_lo + [float(hi)] * (count - c_lo))
    dt = np.float32 if p["dtype"] == "float32" else np.float64
    m = sparse.csc_matrix((np.array(data, dtype=dt), (rows, cols)), shape=(p["n_rows"], len(p["nnz"])))
    if p["fmt"] == "csr":
        m = m.tocsr()
    elif p["fmt"] == "coo":
        m = m.tocoo()

    safe_sub = max(p["subsample"], int(m.shape[0]))
    n_q = min(5, p["subsample"])
    fn = p["fn"]
    if fn == "quantile_transform":
        out = quantile_transform(
            m, n_quantiles=n_q, subsample=safe_sub, ignore_implicit_zeros=p["ignore"], random_state=0, copy=True
        ).tocsc()
        return [[round(float(out[0, j]), 6), round(float(out[p["nnz"][j] - 1, j]), 6)]
                for j in range(len(p["nnz"]))]
    qt = QuantileTransformer(n_quantiles=n_q, subsample=safe_sub, ignore_implicit_zeros=p["ignore"], random_state=0)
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
