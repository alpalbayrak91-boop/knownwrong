"""Condition, sampler, and workaround for KWR-2026-0208."""
import math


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


def sample(rng):
    est = rng.choice(["DTC", "DTR", "RFC", "RFR"])
    is_reg = est in ("DTR", "RFR")
    crit = rng.choice(["squared_error", "friedman_mse"]) if is_reg else rng.choice(["gini", "entropy"])
    d = rng.randint(1, 3)
    n = rng.randint(5, 10)
    mode = rng.randint(0, 9)

    if mode in (0, 1, 2, 3):
        t_feat = rng.randint(0, d - 1)
        X, y = [], []
        for i in range(n):
            row = [float(5 * (f + 1)) for f in range(d)]
            if i < 2:
                row[t_feat] = float(rng.choice([-3.0, -2.0, -1.0, 0.0]))
                y.append(0.0 if is_reg else 0)
            elif i < 4:
                row[t_feat] = None
                y.append(float(rng.choice([0.0, 0.5])) if is_reg else 0)
            else:
                row[t_feat] = float(rng.choice([3.0, 4.0, 5.0, 6.0]))
                y.append(float(rng.choice([8.0, 10.0, 12.0])) if is_reg else rng.choice([1, 1, 2]))
            X.append(row)
    elif mode in (4, 5):
        t_feat = rng.randint(0, d - 1)
        X, y = [], []
        for i in range(n):
            row = [float(4 * (f + 1)) for f in range(d)]
            if i < 2:
                row[t_feat] = float(rng.choice([-2.0, -1.0, 0.0]))
                y.append(0.0 if is_reg else 0)
            elif i < 4:
                row[t_feat] = float(rng.choice([3.0, 4.0, 5.0]))
                y.append(10.0 if is_reg else 1)
            else:
                row[t_feat] = None
                y.append(float(rng.choice([9.0, 10.0])) if is_reg else 1)
            X.append(row)
    elif mode in (6, 7):
        X, y = [], []
        for i in range(n):
            row = [None if (f > 0 and i % 2 == 0) else 7.0 for f in range(d)]
            if i < n // 2:
                row[0] = float(-i - 1)
                y.append(0.0 if is_reg else 0)
            else:
                row[0] = float(i + 2)
                y.append(5.0 if is_reg else 1)
            X.append(row)
    elif mode == 8:
        X = [[0.0] + [1.0] * (d - 1), [None] + [1.0] * (d - 1), [2.0] + [1.0] * (d - 1),
             [0.0] + [1.0] * (d - 1), [2.0] + [1.0] * (d - 1)]
        if is_reg:
            scale = float(rng.randint(2, 20))
            y = [0.0, 0.5 * scale, scale, 0.0, scale]
        else:
            c3 = rng.randint(2, 8)
            y = [0, c3, 1, 0, 1]
    else:
        v0 = float(rng.randint(-4, 8))
        X = [[None if i == 0 else v0 + float(i % 2)] + [1.0] * (d - 1) for i in range(5)]
        c_val = float(rng.randint(0, 5)) if is_reg else rng.randint(0, 2)
        y = [c_val] * 5

    return {"est": est, "criterion": crit, "X": X, "y": y}


def applies(p):
    X, y = p["X"], p["y"]
    stump = _best_stump_core(X, y, p["est"] in ("DTR", "RFR"), p["criterion"])
    if stump is None:
        return False
    _, feat, _, missing_left = stump
    return bool(missing_left) and any(row[feat] is None for row in X)


def workaround(p):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    X = np.array([[np.nan if v is None else v for v in row] for row in p["X"]], dtype=float)
    y = np.array(p["y"], dtype=float if p["est"] in ("DTR", "RFR") else int)
    est, crit = p["est"], p["criterion"]
    if est == "DTC":
        t = DecisionTreeClassifier(max_depth=1, criterion=crit, random_state=0).fit(X, y).tree_
    elif est == "DTR":
        t = DecisionTreeRegressor(max_depth=1, criterion=crit, random_state=0).fit(X, y).tree_
    elif est == "RFC":
        t = RandomForestClassifier(n_estimators=1, bootstrap=False, max_features=None, max_depth=1, criterion=crit, random_state=0).fit(X, y).estimators_[0].tree_
    else:
        t = RandomForestRegressor(n_estimators=1, bootstrap=False, max_features=None, max_depth=1, criterion=crit, random_state=0).fit(X, y).estimators_[0].tree_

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
