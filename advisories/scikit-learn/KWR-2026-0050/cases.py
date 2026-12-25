"""Decision trees and forests misfit columns whose NaNs are shadowed by earlier columns' first-seen NaNs."""


def cases():
    return [
        ("DTR: col 0 first NaN shadows col 1, nan left", True,
         {"est": "DTR", "criterion": "squared_error",
          "X": [[None, None], [1.0, 0.0], [1.0, 1.0]], "y": [0.0, 0.0, 1.0]}),
        ("DTR: col 0 first NaN shadows col 1, nan right", True,
         {"est": "DTR", "criterion": "squared_error",
          "X": [[None, None], [1.0, 0.0], [1.0, 1.0]], "y": [1.0, 0.0, 1.0]}),
        ("DTC: col 0 first NaN shadows col 1, gini", True,
         {"est": "DTC", "criterion": "gini",
          "X": [[None, None], [1.0, 0.0], [1.0, 1.0]], "y": [0, 0, 1]}),
        ("RFR: staggered cols 0 and 1 shadow col 2 across two rows", True,
         {"est": "RFR", "criterion": "squared_error",
          "X": [[None, 1.0, None], [1.0, None, None], [1.0, 1.0, 0.0], [1.0, 1.0, 2.0]], "y": [0.0, 0.0, 0.0, 10.0]}),
        ("DTR: two identical [None, None] rows discover col 1 on row 1 (not shadowed)", False,
         {"est": "DTR", "criterion": "squared_error",
          "X": [[None, None], [None, None], [1.0, 0.0], [1.0, 2.0]], "y": [0.0, 0.0, 0.0, 10.0]}),
        ("DTR: col 1 NaN is first in its row", False,
         {"est": "DTR", "criterion": "squared_error",
          "X": [[0.0, None], [1.0, 0.0], [1.0, 1.0]], "y": [0.0, 0.0, 1.0]}),
        ("DTR: pure missing-vs-present split on unshadowed column", False,
         {"est": "DTR", "criterion": "squared_error",
          "X": [[1.0, None], [1.0, 0.0], [1.0, 0.0]], "y": [1.0, 0.0, 0.0]}),
        ("DTC: no NaNs at all", False,
         {"est": "DTC", "criterion": "gini",
          "X": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], "y": [0, 0, 1]}),
    ]


def _routed_leaf_loss(model, X, y_list, is_reg):
    leaves = model.apply(X)
    if hasattr(leaves, "tolist"):
        leaves = leaves.tolist()
    if leaves and isinstance(leaves[0], list):
        leaves = [row[0] for row in leaves]
    groups = {}
    for idx, lf in enumerate(leaves):
        groups.setdefault(int(lf), []).append(idx)
    total = 0.0
    for idxs in groups.values():
        if is_reg:
            m = sum(y_list[i] for i in idxs) / len(idxs)
            total += sum((y_list[i] - m) ** 2 for i in idxs)
        else:
            counts = {}
            for i in idxs:
                counts[y_list[i]] = counts.get(y_list[i], 0) + 1
            gini = 1.0 - sum((c / len(idxs)) ** 2 for c in counts.values())
            total += gini * len(idxs)
    return float(total)


def observed(p):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    est, crit = p["est"], p["criterion"]
    is_reg = est in ("DTR", "RFR")
    X = np.array([[np.nan if v is None else v for v in row] for row in p["X"]], dtype=float)
    y = np.array(p["y"], dtype=float if is_reg else int)
    if est == "DTR":
        m = DecisionTreeRegressor(max_depth=1, criterion=crit, random_state=0).fit(X, y)
    elif est == "DTC":
        m = DecisionTreeClassifier(max_depth=1, criterion=crit, random_state=0).fit(X, y)
    elif est == "RFR":
        m = RandomForestRegressor(n_estimators=1, bootstrap=False, max_features=None, max_depth=1, criterion=crit, random_state=0).fit(X, y)
    elif est == "RFC":
        m = RandomForestClassifier(n_estimators=1, bootstrap=False, max_features=None, max_depth=1, criterion=crit, random_state=0).fit(X, y)
    else:
        raise ValueError(est)
    return _routed_leaf_loss(m, X, p["y"], is_reg)


def expected(p):
    X, y = p["X"], p["y"]
    n, d = len(X), len(X[0])
    is_reg = p["est"] in ("DTR", "RFR")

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
    for j in range(d):
        present = [i for i in range(n) if X[i][j] is not None]
        missing = [i for i in range(n) if X[i][j] is None]
        if present and missing:
            best = min(best, node_loss(present) + node_loss(missing))
        values = sorted({X[i][j] for i in present})
        for k in range(len(values) - 1):
            thr = 0.5 * (values[k] + values[k + 1])
            for nan_left in (True, False):
                left, right = [], []
                for i, row in enumerate(X):
                    v = row[j]
                    if v is None:
                        (left if nan_left else right).append(i)
                    elif v < thr:
                        left.append(i)
                    else:
                        right.append(i)
                if left and right:
                    best = min(best, node_loss(left) + node_loss(right))
    return float(best)
