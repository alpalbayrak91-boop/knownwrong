"""DecisionTreeRegressor can miss the optimal NaN split when earlier same-row NaNs hide a later feature's NaNs.

The per-row NaN scan stops at the first NaN, so a later column whose NaNs are all
preceded by another NaN in the same row is treated as NaN-free, and splits that send
its missing values to the left child are never considered.
"""


def cases():
    return [
        ("nan in col 0 hides nan in col 1, best split on col 1", True,
         {"X": [[None, None], [1.0, 0.0], [1.0, 1.0]], "y": [0.0, 0.0, 1.0]}),
        ("nan in col 0 hides nan in col 2, best split on col 2", True,
         {"X": [[None, None, None], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]], "y": [0.0, 0.0, 1.0]}),
        ("nan in col 0 hides nan in col 1, 4 rows", True,
         {"X": [[None, None], [1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], "y": [0.0, 0.0, 1.0, 1.0]}),
        ("nan only in the last column", False,
         {"X": [[0.0, None], [0.0, 1.0], [1.0, 1.0]], "y": [0.0, 0.0, 1.0]}),
        ("no nan at all", False,
         {"X": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], "y": [0.0, 0.0, 1.0]}),
        ("nan in col 0 but the split is on col 0", False,
         {"X": [[None, 0.0], [1.0, 0.0], [1.0, 1.0]], "y": [0.0, 0.0, 1.0]}),
        ("col 1 nan is the first nan in its row, so it is detected", False,
         {"X": [[0.0, None], [1.0, 0.0], [1.0, 1.0]], "y": [0.0, 0.0, 1.0]}),
    ]


def observed(p):
    import numpy as np
    from sklearn.tree import DecisionTreeRegressor

    X = np.array([[np.nan if v is None else v for v in row] for row in p["X"]], dtype=float)
    y = np.array(p["y"], dtype=float)
    tree = DecisionTreeRegressor(max_depth=1, random_state=0).fit(X, y)
    # Sum of squared errors of the two children of the root split.
    return float(tree.tree_.impurity[1] * tree.tree_.n_node_samples[1]
                 + tree.tree_.impurity[2] * tree.tree_.n_node_samples[2])


def expected(p):
    # A depth-1 regression tree minimises the total within-child sum of squared errors
    # over all splits of the form "feature j < threshold, missing values go left or right".
    # We enumerate every such split by brute force and return the minimum.
    X, y = p["X"], p["y"]
    n, d = len(X), len(X[0])

    def sse(idx):
        if not idx:
            return 0.0
        m = sum(y[i] for i in idx) / len(idx)
        return sum((y[i] - m) ** 2 for i in idx)

    best = sse(list(range(n)))  # no split at all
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
                    best = min(best, sse(left) + sse(right))
    return best
