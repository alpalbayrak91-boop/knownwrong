import random


def sample(rng: random.Random):
    subsample = rng.choice([6, 8, 10, 12])
    n_cols = rng.choice([2, 3])
    fmt = rng.choice(["csc", "csr", "coo"])
    dtype = rng.choice(["float64", "float32"])
    fn = rng.choice(["fit", "fit_transform", "transform", "quantile_transform"])
    ignore = rng.choice([True, True, True, False])

    nnz, lows, highs = [], [], []
    if ignore and rng.random() < 0.5:
        big = rng.randint(subsample + 1, 2 * subsample - 1)
        small = rng.randint(2, subsample)
        nnz = [small, big] if n_cols == 2 else [small, big, rng.randint(2, subsample)]
        rng.shuffle(nnz)
        n_rows = subsample * max(nnz) + rng.randint(1, 60)
        for _ in range(n_cols):
            if rng.random() < 0.5:
                lo = float(rng.randint(1, 8))
                hi = lo + float(rng.randint(1, 6))
            else:
                hi = -float(rng.randint(1, 8))
                lo = hi - float(rng.randint(1, 6))
            lows.append(lo)
            highs.append(hi)
    else:
        mode = "ignore_false" if not ignore else rng.choice(["small_nnz", "enough_rows", "zero_vals"])
        if mode == "small_nnz":
            nnz = [rng.randint(2, subsample) for _ in range(n_cols)]
            n_rows = subsample * max(nnz) + rng.randint(1, 50)
            for _ in range(n_cols):
                if rng.random() < 0.5:
                    lo = float(rng.randint(1, 8))
                    hi = lo + float(rng.randint(1, 5))
                else:
                    hi = -float(rng.randint(1, 8))
                    lo = hi - float(rng.randint(1, 5))
                lows.append(lo)
                highs.append(hi)
        elif mode == "enough_rows":
            big = rng.randint(subsample + 1, 2 * subsample - 1)
            nnz = [rng.randint(2, subsample), big][:n_cols]
            if len(nnz) < n_cols:
                nnz.append(rng.randint(2, subsample))
            n_rows = rng.randint(max(nnz) + 1, subsample * min(c for c in nnz if c > subsample))
            for _ in range(n_cols):
                val = float(rng.randint(1, 9)) * rng.choice([1.0, -1.0])
                lows.append(val)
                highs.append(val)
        elif mode == "zero_vals":
            big = rng.randint(subsample + 1, 2 * subsample - 1)
            nnz = [rng.randint(2, subsample), big][:n_cols]
            if len(nnz) < n_cols:
                nnz.append(big)
            n_rows = subsample * max(nnz) + rng.randint(1, 40)
            lows = [0.0] * n_cols
            highs = [0.0] * n_cols
        else:
            nnz = [rng.randint(2, subsample + 4) for _ in range(n_cols)]
            n_rows = max(nnz) + rng.randint(5, 150)
            for _ in range(n_cols):
                val = float(rng.randint(1, 9))
                lows.append(val)
                highs.append(val)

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
        count > p["subsample"]
        and p["n_rows"] > p["subsample"] * count
        and (lo != 0.0 or hi != 0.0)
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

    safe_sub = max(p["subsample"], int(sparse.csc_matrix(m).getnnz(axis=0).max()))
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
