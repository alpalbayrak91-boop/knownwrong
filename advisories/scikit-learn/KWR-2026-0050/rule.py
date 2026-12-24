import random


def sample(rng):
    est = rng.choice(["DTR", "DTC", "RFR", "RFC"])
    criterion = "squared_error" if est in ("DTR", "RFR") else "gini"
    mode = rng.choice(["shadowed_left", "shadowed_right", "unshadowed", "no_nan", "col0_split"])
    d = rng.choice([2, 3])
    nan_rows = rng.randint(1, 2)
    low_n = rng.randint(1, 2)
    high_n = rng.randint(1, 2)
    target_col = d - 1

    if mode in ("shadowed_left", "shadowed_right"):
        X, y = [], []
        nan_y = 0 if mode == "shadowed_left" else 1
        for _ in range(nan_rows):
            row = [0.0] * d
            row[0] = None
            row[target_col] = None
            X.append(row)
            y.append(float(nan_y) if est in ("DTR", "RFR") else nan_y)
        for k in range(low_n):
            row = [1.0] * d
            row[target_col] = float(k)
            X.append(row)
            y.append(0.0 if est in ("DTR", "RFR") else 0)
        for k in range(high_n):
            row = [1.0] * d
            row[target_col] = float(low_n + 2 + k)
            X.append(row)
            y.append(1.0 if est in ("DTR", "RFR") else 1)
    elif mode == "unshadowed":
        X, y = [], []
        nan_y = rng.choice([0, 1])
        for _ in range(nan_rows):
            row = [1.0] * d
            row[target_col] = None
            X.append(row)
            y.append(float(nan_y) if est in ("DTR", "RFR") else nan_y)
        for k in range(low_n):
            row = [1.0] * d
            row[target_col] = float(k)
            X.append(row)
            y.append(0.0 if est in ("DTR", "RFR") else 0)
        for k in range(high_n):
            row = [1.0] * d
            row[target_col] = float(low_n + 2 + k)
            X.append(row)
            y.append(1.0 if est in ("DTR", "RFR") else 1)
    elif mode == "no_nan":
        X, y = [], []
        for k in range(low_n + 1):
            row = [1.0] * d
            row[target_col] = float(k)
            X.append(row)
            y.append(0.0 if est in ("DTR", "RFR") else 0)
        for k in range(high_n + 1):
            row = [1.0] * d
            row[target_col] = float(low_n + 3 + k)
            X.append(row)
            y.append(1.0 if est in ("DTR", "RFR") else 1)
    else:
        X, y = [], []
        for _ in range(nan_rows):
            row = [0.0] * d
            row[0] = None
            X.append(row)
            y.append(0.0 if est in ("DTR", "RFR") else 0)
        for k in range(low_n):
            row = [0.0] * d
            row[0] = float(k)
            X.append(row)
            y.append(0.0 if est in ("DTR", "RFR") else 0)
        for k in range(high_n):
            row = [0.0] * d
            row[0] = float(low_n + 2 + k)
            X.append(row)
            y.append(1.0 if est in ("DTR", "RFR") else 1)
    return {"est": est, "criterion": criterion, "X": X, "y": y}


def applies(p):
    X, y = p["X"], p["y"]
    d = len(X[0])
    shadowed = set()
    for j in range(1, d):
        nan_rows = [i for i, row in enumerate(X) if row[j] is None]
        if nan_rows and all(any(X[i][c] is None for c in range(j)) for i in nan_rows):
            shadowed.add(j)
    if not shadowed:
        return False
    # Check if no unshadowed column can achieve a pure split while a shadowed one can.
    for j in range(d):
        if j in shadowed:
            continue
        vals = sorted({row[j] for row in X if row[j] is not None})
        for a, b in zip(vals, vals[1:]):
            thr = 0.5 * (a + b)
            for nan_left in (True, False):
                left = [y[i] for i, row in enumerate(X) if (nan_left if row[j] is None else row[j] < thr)]
                right = [y[i] for i, row in enumerate(X) if not (nan_left if row[j] is None else row[j] < thr)]
                if left and right and len(set(left)) == 1 and len(set(right)) == 1:
                    return False
    return True


def workaround(p):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    X = np.array([[np.nan if v is None else v for v in row] for row in p["X"]], dtype=float)
    est, crit = p["est"], p["criterion"]
    y = np.array(p["y"], dtype=float if est in ("DTR", "RFR") else int)
    d = X.shape[1]
    best = float("inf")
    for first in range(d):
        order = [first] + [c for c in range(d) if c != first]
        Xp = X[:, order]
        if est == "DTR":
            t = DecisionTreeRegressor(max_depth=1, criterion=crit, random_state=0).fit(Xp, y).tree_
        elif est == "DTC":
            t = DecisionTreeClassifier(max_depth=1, criterion=crit, random_state=0).fit(Xp, y).tree_
        elif est == "RFR":
            t = RandomForestRegressor(n_estimators=1, bootstrap=False, max_features=None, max_depth=1, criterion=crit, random_state=0).fit(Xp, y).estimators_[0].tree_
        else:
            t = RandomForestClassifier(n_estimators=1, bootstrap=False, max_features=None, max_depth=1, criterion=crit, random_state=0).fit(Xp, y).estimators_[0].tree_
        loss = float(t.impurity[0] * t.n_node_samples[0]) if t.node_count < 3 else float(t.impurity[1] * t.n_node_samples[1] + t.impurity[2] * t.n_node_samples[2])
        if loss < best:
            best = loss
    return best
