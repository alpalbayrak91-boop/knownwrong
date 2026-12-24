"""Decision trees and forests miss NaNs in later columns shadowed by earlier same-row NaNs."""


def cases():
    return [
        ("DTR: col 0 NaN shadows col 1, nan left", True,
         {"est": "DTR", "criterion": "squared_error",
          "X": [[None, None], [1.0, 0.0], [1.0, 1.0]], "y": [0.0, 0.0, 1.0]}),
        ("DTR: col 0 NaN shadows col 1, nan right", True,
         {"est": "DTR", "criterion": "squared_error",
          "X": [[None, None], [1.0, 0.0], [1.0, 1.0]], "y": [1.0, 0.0, 1.0]}),
        ("DTC: col 0 NaN shadows col 1, gini", True,
         {"est": "DTC", "criterion": "gini",
          "X": [[None, None], [1.0, 0.0], [1.0, 1.0]], "y": [0, 0, 1]}),
        ("RFR: col 0 NaN shadows col 2, 4 rows", True,
         {"est": "RFR", "criterion": "squared_error",
          "X": [[None, None, None], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 0.0, 2.0]], "y": [0.0, 0.0, 1.0, 1.0]}),
        ("DTR: col 1 NaN is first in its row", False,
         {"est": "DTR", "criterion": "squared_error",
          "X": [[0.0, None], [1.0, 0.0], [1.0, 1.0]], "y": [0.0, 0.0, 1.0]}),
        ("DTC: no NaNs at all", False,
         {"est": "DTC", "criterion": "gini",
          "X": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], "y": [0, 0, 1]}),
        ("DTR: NaN only in col 0, split on col 0", False,
         {"est": "DTR", "criterion": "squared_error",
          "X": [[None, 0.0], [0.0, 0.0], [1.0, 0.0]], "y": [0.0, 0.0, 1.0]}),
    ]


def _fit_impurity(p, X):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    est, crit = p["est"], p["criterion"]
    y = np.array(p["y"], dtype=float if est in ("DTR", "RFR") else int)
    if est == "DTR":
        t = DecisionTreeRegressor(max_depth=1, criterion=crit, random_state=0).fit(X, y).tree_
    elif est == "DTC":
        t = DecisionTreeClassifier(max_depth=1, criterion=crit, random_state=0).fit(X, y).tree_
    elif est == "RFR":
        t = RandomForestRegressor(n_estimators=1, bootstrap=False, max_features=None, max_depth=1, criterion=crit, random_state=0).fit(X, y).estimators_[0].tree_
    elif est == "RFC":
        t = RandomForestClassifier(n_estimators=1, bootstrap=False, max_features=None, max_depth=1, criterion=crit, random_state=0).fit(X, y).estimators_[0].tree_
    else:
        raise ValueError(est)
    if t.node_count < 3:
        return float(t.impurity[0] * t.n_node_samples[0])
    return float(t.impurity[1] * t.n_node_samples[1] + t.impurity[2] * t.n_node_samples[2])


def observed(p):
    import numpy as np

    X = np.array([[np.nan if v is None else v for v in row] for row in p["X"]], dtype=float)
    return _fit_impurity(p, X)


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
        values = sorted({row[j] for row in X if row[j] is not None})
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
