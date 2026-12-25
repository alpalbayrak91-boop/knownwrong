"""Condition, sampler, and workaround for KWR-2026-0050."""


def _col_best_loss(X, y, j, is_reg):
    n = len(X)

    def node_loss(idx):
        if not idx:
            return 0.0
        if is_reg:
            m = sum(y[i] for i in idx) / len(idx)
            return sum((y[i] - m) ** 2 for i in idx)
        counts = {}
        for i in idx:
            counts[y[i]] = counts.get(y[i], 0) + 1
        gini = 1.0 - sum((c / len(idx)) ** 2 for c in counts.values())
        return gini * len(idx)

    best = node_loss(list(range(n)))
    present = [i for i in range(n) if X[i][j] is not None]
    missing = [i for i in range(n) if X[i][j] is None]
    if present and missing:
        best = min(best, node_loss(present) + node_loss(missing))
    values = sorted({X[i][j] for i in present})
    for k in range(len(values) - 1):
        thr = 0.5 * (values[k] + values[k + 1])
        for nan_left in (True, False):
            left = [i for i in range(n) if (nan_left if X[i][j] is None else X[i][j] < thr)]
            right = [i for i in range(n) if not (nan_left if X[i][j] is None else X[i][j] < thr)]
            if left and right:
                best = min(best, node_loss(left) + node_loss(right))
    return best, node_loss(list(range(n)))


def sample(rng):
    est = rng.choice(["DTR", "DTC", "RFR", "RFC"])
    is_reg = est in ("DTR", "RFR")
    crit = "squared_error" if is_reg else "gini"
    d = rng.choice([2, 3, 4])
    mode = rng.randint(0, 9)

    if mode in (0, 1, 2):
        j = rng.randint(1, d - 1)
        nan_left = rng.choice([True, False])
        jit = float(rng.randint(1, 25))
        r0 = [0.0] * d
        r0[0], r0[j] = None, None
        X = [r0]
        if mode == 2:
            for _ in range(3):
                r = [jit] * d
                r[j] = 0.0
                X.append(r)
            y = [10.0, 0.0, 0.0, 0.0] if is_reg else [1, 0, 0, 0]
        else:
            for k in range(3):
                r = [jit] * d
                r[j] = float(k)
                X.append(r)
            if nan_left:
                y = [0.0, 0.0, 10.0, 10.0] if is_reg else [0, 0, 1, 1]
            else:
                y = [10.0, 0.0, 10.0, 10.0] if is_reg else [1, 0, 1, 1]
    elif mode in (3, 4) and d >= 3:
        jit = float(rng.randint(1, 30))
        r0 = [jit] * d
        r0[0], r0[d - 1] = None, None
        r1 = [jit] * d
        r1[1], r1[d - 1] = None, None
        r2 = [jit] * d
        r2[d - 1] = 0.0
        r3 = [jit] * d
        r3[d - 1] = 2.0
        X = [r0, r1, r2, r3]
        y = [0.0, 0.0, 0.0, 10.0] if is_reg else [0, 0, 0, 1]
    elif mode in (5, 6):
        j = rng.randint(1, d - 1)
        jit = float(rng.randint(1, 30))
        X = []
        if mode == 5:
            for _ in range(2):
                r = [jit] * d
                r[0], r[j] = None, None
                X.append(r)
        else:
            r0 = [jit] * d
            r0[0], r0[j] = None, 0.0
            r1 = [jit] * d
            r1[0], r1[j] = None, None
            X.extend([r0, r1])
        for v in (0.0, 1.0, 2.0):
            r = [jit] * d
            r[j] = v
            X.append(r)
        y = [0.0, 0.0, 0.0, 10.0, 10.0] if is_reg else [0, 0, 0, 1, 1]
    else:
        n = rng.randint(4, 7)
        X = []
        for i in range(n):
            row = [float(rng.randint(-3, 5)) for _ in range(d)]
            if mode == 8 and i == 0:
                c = rng.randint(0, d - 1)
                row[c] = None
            X.append(row)
        y = [float(rng.randint(0, 5)) if is_reg else rng.randint(0, 1) for _ in range(n)]

    return {"est": est, "criterion": crit, "X": X, "y": y}


def applies(p):
    X, y = p["X"], p["y"]
    d = len(X[0])
    is_reg = p["est"] in ("DTR", "RFR")

    isnan_out = [False] * d
    for row in X:
        for c in range(d):
            if isnan_out[c]:
                continue
            if row[c] is None:
                isnan_out[c] = True
                break

    shadowed = {j for j in range(d) if any(row[j] is None for row in X) and not isnan_out[j]}
    if not shadowed:
        return False

    losses = {}
    root_loss = None
    for j in range(d):
        losses[j], root_loss = _col_best_loss(X, y, j, is_reg)

    best_shadowed = min(losses[j] for j in shadowed)
    if best_shadowed >= root_loss - 1e-12:
        return False
    unshadowed = [j for j in range(d) if j not in shadowed]
    best_unshadowed = min((losses[j] for j in unshadowed), default=root_loss)
    return best_shadowed <= best_unshadowed + 1e-12


def workaround(p):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    X = np.array([[np.nan if v is None else v for v in row] for row in p["X"]], dtype=float)
    est, crit = p["est"], p["criterion"]
    is_reg = est in ("DTR", "RFR")
    y_list = p["y"]
    y = np.array(y_list, dtype=float if is_reg else int)
    nan_cols = [j for j in range(X.shape[1]) if np.isnan(X[:, j]).any()]
    if nan_cols:
        pad = np.zeros((len(nan_cols), X.shape[1]), dtype=float)
        for r_idx, c_idx in enumerate(nan_cols):
            pad[r_idx, c_idx] = np.nan
        X_fit = np.vstack([pad, X])
        y_fit = np.concatenate([np.repeat(y[:1], len(nan_cols)), y])
        w_fit = np.concatenate([np.zeros(len(nan_cols)), np.ones(len(y))])
    else:
        X_fit, y_fit, w_fit = X, y, np.ones(len(y))

    if est == "DTR":
        m = DecisionTreeRegressor(max_depth=1, criterion=crit, random_state=0).fit(X_fit, y_fit, sample_weight=w_fit)
    elif est == "DTC":
        m = DecisionTreeClassifier(max_depth=1, criterion=crit, random_state=0).fit(X_fit, y_fit, sample_weight=w_fit)
    elif est == "RFR":
        m = RandomForestRegressor(n_estimators=1, bootstrap=False, max_features=None, max_depth=1, criterion=crit, random_state=0).fit(X_fit, y_fit, sample_weight=w_fit)
    else:
        m = RandomForestClassifier(n_estimators=1, bootstrap=False, max_features=None, max_depth=1, criterion=crit, random_state=0).fit(X_fit, y_fit, sample_weight=w_fit)

    leaves = m.apply(X).tolist()
    if leaves and isinstance(leaves[0], list):
        leaves = [r[0] for r in leaves]
    groups = {}
    for idx, lf in enumerate(leaves):
        groups.setdefault(int(lf), []).append(idx)
    loss = 0.0
    for idxs in groups.values():
        if is_reg:
            mu = sum(y_list[i] for i in idxs) / len(idxs)
            loss += sum((y_list[i] - mu) ** 2 for i in idxs)
        else:
            counts = {}
            for i in idxs:
                counts[y_list[i]] = counts.get(y_list[i], 0) + 1
            loss += (1.0 - sum((c / len(idxs)) ** 2 for c in counts.values())) * len(idxs)
    return float(loss)
