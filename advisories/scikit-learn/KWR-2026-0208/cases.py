"""Tree and forest decision_path misroutes NaN samples when a split routes missing values left."""
import math


def cases():
    return [
        ("DTC: NaNs at split, missing goes left", True,
         {"est": "DTC", "criterion": "gini", "X": [[0.0], [None], [None], [2.0], [3.0]], "y": [0, 0, 0, 1, 1]}),
        ("DTR: NaNs at split, missing goes left", True,
         {"est": "DTR", "criterion": "squared_error", "X": [[0.0], [None], [None], [2.0], [3.0]], "y": [0, 0, 0, 1, 1]}),
        ("RFC: multiclass noisy split, missing goes left", True,
         {"est": "RFC", "criterion": "gini",
          "X": [[7.0, 0.0], [7.0, None], [7.0, None], [7.0, 2.0], [7.0, 3.0], [7.0, 4.0]], "y": [0, 0, 0, 1, 1, 2]}),
        ("RFR: NaNs at split, missing goes left", True,
         {"est": "RFR", "criterion": "squared_error", "X": [[0.0], [None], [None], [2.0], [3.0]], "y": [0, 0, 0, 1, 1]}),
        ("DTC: no NaN at the split", False,
         {"est": "DTC", "criterion": "gini", "X": [[0.0], [1.0], [2.0], [3.0]], "y": [0, 0, 1, 1]}),
        ("DTR: NaN at split, missing goes right", False,
         {"est": "DTR", "criterion": "squared_error", "X": [[0.0], [1.0], [2.0], [3.0], [None], [None]], "y": [0, 0, 1, 1, 1, 1]}),
        ("DTR: exact tie on missing direction routes right", False,
         {"est": "DTR", "criterion": "squared_error", "X": [[0.0], [None], [2.0], [0.0], [2.0]], "y": [0.0, 5.0, 10.0, 0.0, 10.0]}),
        ("DTC: NaNs only in an unused feature", False,
         {"est": "DTC", "criterion": "gini", "X": [[0.0, None], [1.0, 6.0], [2.0, None], [3.0, 7.0]], "y": [0, 0, 1, 1]}),
    ]


def _make_est(p):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    est = p["est"]
    crit = p["criterion"]
    if est == "DTC":
        return DecisionTreeClassifier(max_depth=1, criterion=crit, random_state=0)
    if est == "DTR":
        return DecisionTreeRegressor(max_depth=1, criterion=crit, random_state=0)
    if est == "RFC":
        return RandomForestClassifier(n_estimators=1, bootstrap=False, max_features=None, max_depth=1, criterion=crit, random_state=0)
    if est == "RFR":
        return RandomForestRegressor(n_estimators=1, bootstrap=False, max_features=None, max_depth=1, criterion=crit, random_state=0)
    raise ValueError(est)


def observed(p):
    import numpy as np

    X = np.array([[np.nan if v is None else v for v in row] for row in p["X"]], dtype=float)
    y = np.array(p["y"], dtype=float if p["est"] in ("DTR", "RFR") else int)
    model = _make_est(p).fit(X, y)
    res = model.decision_path(X)
    ind = res[0] if isinstance(res, tuple) else res
    return ind.toarray().astype(int).tolist()


def _best_stump_core(X, y, is_reg, criterion):
    n = len(y)

    def impurity(rows):
        if is_reg:
            m = sum(y[i] for i in rows) / len(rows)
            return sum((y[i] - m) ** 2 for i in rows) / len(rows)
        counts = {}
        for i in rows:
            counts[y[i]] = counts.get(y[i], 0) + 1
        if criterion in ("entropy", "log_loss"):
            return -sum((c / len(rows)) * math.log2(c / len(rows)) for c in counts.values() if c > 0)
        return 1.0 - sum((c / len(rows)) ** 2 for c in counts.values())

    root_imp = impurity(list(range(n)))
    if root_imp <= 1e-15:
        return None
    best = None
    for feat in range(len(X[0])):
        present = [i for i in range(n) if X[i][feat] is not None]
        missing = [i for i in range(n) if X[i][feat] is None]
        vals = sorted({float(X[i][feat]) for i in present})
        for a, b in zip(vals, vals[1:]):
            thr = 0.5 * (a + b)
            bl = [i for i in present if X[i][feat] <= thr]
            br = [i for i in present if X[i][feat] > thr]
            for missing_left in (False, True):
                left = bl + (missing if missing_left else [])
                right = br + ([] if missing_left else missing)
                if not left or not right:
                    continue
                score = (len(left) * impurity(left) + len(right) * impurity(right)) / n
                if score >= root_imp - 1e-12:
                    continue
                if best is None or score < best[0] - 1e-12:
                    best = (score, feat, thr, missing_left)
    return best


def expected(p):
    X, y = p["X"], p["y"]
    stump = _best_stump_core(X, y, p["est"] in ("DTR", "RFR"), p["criterion"])
    if stump is None:
        return [[1] for _ in X]
    _, feat, thr, missing_left = stump
    out = []
    for row in X:
        v = row[feat]
        go_left = missing_left if v is None else v <= thr
        out.append([1, 1, 0] if go_left else [1, 0, 1])
    return out
