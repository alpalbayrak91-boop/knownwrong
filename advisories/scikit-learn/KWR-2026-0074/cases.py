"""RidgeClassifier with unsigned integer y: LabelBinarizer wraps -1 to a huge positive value."""
import math


def cases():
    # Tiny, well-conditioned 2-class problems: X is 4x1, y has two classes.
    X = [[0.0], [1.0], [2.0], [3.0]]
    return [
        ("uint8 labels", True, {"X": X, "y": [0, 1, 0, 1], "dtype": "uint8"}),
        ("uint16 labels", True, {"X": X, "y": [0, 1, 0, 1], "dtype": "uint16"}),
        ("uint32 labels", True, {"X": X, "y": [0, 1, 0, 1], "dtype": "uint32"}),
        ("uint64 labels", True, {"X": X, "y": [0, 1, 0, 1], "dtype": "uint64"}),
        ("int64 labels", False, {"X": X, "y": [0, 1, 0, 1], "dtype": "int64"}),
        ("int32 labels", False, {"X": X, "y": [0, 1, 0, 1], "dtype": "int32"}),
        ("float64 labels", False, {"X": X, "y": [0, 1, 0, 1], "dtype": "float64"}),
    ]


def observed(p):
    import numpy as np
    from sklearn.linear_model import RidgeClassifier

    X = np.asarray(p["X"], dtype=float)
    y = np.asarray(p["y"]).astype(p["dtype"])
    clf = RidgeClassifier(alpha=1.0).fit(X, y)
    return [float(v) for v in clf.decision_function(X)]


def expected(p):
    # RidgeClassifier fits a ridge regression on the {-1, +1} binarised labels and
    # decision_function is the linear predictor X @ coef_ + intercept_. With a single
    # feature and alpha=1, the closed-form ridge solution is:
    #   coef = sum(x_i * t_i) / (sum(x_i^2) + alpha),  intercept = mean(t) - coef * mean(x)
    # where t_i = +1 for the positive class (label 1) and -1 for the negative class (0).
    # The correct result must not depend on the integer dtype of y.
    X = [row[0] for row in p["X"]]
    y = p["y"]
    alpha = 1.0
    t = [1.0 if v == 1 else -1.0 for v in y]
    n = len(X)
    mx = sum(X) / n
    mt = sum(t) / n
    sxx = sum((x - mx) ** 2 for x in X)
    sxt = sum((x - mx) * (ti - mt) for x, ti in zip(X, t))
    coef = sxt / (sxx + alpha)
    intercept = mt - coef * mx
    return [coef * x + intercept for x in X]
