import random


def sample(rng):
    est = rng.choice(["DTC", "DTR", "RFC", "RFR"])
    criterion = rng.choice(["gini", "entropy"]) if est in ("DTC", "RFC") else rng.choice(["squared_error", "friedman_mse"])
    mode = rng.choice(["left_nan", "left_nan", "right_nan", "no_nan", "unused_nan"])
    low_vals = sorted([round(rng.uniform(0.0, 1.5), 2) for _ in range(rng.randint(2, 3))])
    high_vals = sorted([round(rng.uniform(4.0, 6.0), 2) for _ in range(rng.randint(2, 3))])
    n_nan = rng.randint(1, 3)

    if mode == "left_nan":
        col = low_vals + [None] * n_nan + high_vals
        y = [0] * (len(low_vals) + n_nan) + [1] * len(high_vals)
        if rng.random() < 0.5:
            X = [[v] for v in col]
        else:
            X = [[5.0, v] for v in col]
    elif mode == "right_nan":
        col = low_vals + high_vals + [None] * n_nan
        y = [0] * len(low_vals) + [1] * (len(high_vals) + n_nan)
        X = [[v] for v in col]
    elif mode == "no_nan":
        col = low_vals + high_vals
        y = [0] * len(low_vals) + [1] * len(high_vals)
        X = [[v] for v in col]
    else:
        col = low_vals + high_vals
        y = [0] * len(low_vals) + [1] * len(high_vals)
        X = [[v, None if i % 2 == 0 else 1.0] for i, v in enumerate(col)]
    return {"est": est, "criterion": criterion, "X": X, "y": y}


def applies(p):
    # Check if the unique pure stump routes NaN samples to the left child.
    X, y = p["X"], p["y"]
    n = len(y)
    for feat in range(len(X[0])):
        present = [i for i in range(n) if X[i][feat] is not None]
        missing = [i for i in range(n) if X[i][feat] is None]
        if not missing:
            continue
        vals = sorted({X[i][feat] for i in present})
        for a, b in zip(vals, vals[1:]):
            thr = 0.5 * (a + b)
            left = [i for i in present if X[i][feat] <= thr] + missing
            right = [i for i in present if X[i][feat] > thr]
            if left and right and len({y[i] for i in left}) == 1 and len({y[i] for i in right}) == 1:
                return True
    return False


def workaround(p):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    X = np.array([[np.nan if v is None else v for v in row] for row in p["X"]], dtype=float)
    y = np.array(p["y"], dtype=float if p["est"] in ("DTR", "RFR") else int)
    est, crit = p["est"], p["criterion"]
    if est == "DTC":
        model = DecisionTreeClassifier(max_depth=1, criterion=crit, random_state=0).fit(X, y)
        t = model.tree_
    elif est == "DTR":
        model = DecisionTreeRegressor(max_depth=1, criterion=crit, random_state=0).fit(X, y)
        t = model.tree_
    elif est == "RFC":
        model = RandomForestClassifier(n_estimators=1, bootstrap=False, max_depth=1, criterion=crit, random_state=0).fit(X, y)
        t = model.estimators_[0].tree_
    else:
        model = RandomForestRegressor(n_estimators=1, bootstrap=False, max_depth=1, criterion=crit, random_state=0).fit(X, y)
        t = model.estimators_[0].tree_

    out = []
    for row in X:
        path = [0] * t.node_count
        node = 0
        while True:
            path[node] = 1
            left = int(t.children_left[node])
            if left == int(t.children_right[node]):
                break
            val = float(row[int(t.feature[node])])
            if np.isnan(val):
                go_left = bool(t.missing_go_to_left[node])
            else:
                go_left = val <= float(t.threshold[node])
            node = left if go_left else int(t.children_right[node])
        out.append(path)
    return out
