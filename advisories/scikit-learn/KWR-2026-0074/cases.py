"""Unsigned integer y wraps negative binarized labels in label_binarize, LabelBinarizer, RidgeClassifier, and RidgeClassifierCV."""


def cases():
    X_bin = [[-3.0], [-2.0], [2.0], [3.0]]
    X_mc = [[-4.0, 0.0], [-3.0, 0.0], [0.0, 4.0], [0.0, 3.0], [4.0, -4.0], [3.0, -3.0]]
    return [
        ("RidgeClassifier binary uint8 decision_function", True, {
            "family": "ridge", "fn": "decision_function", "X": X_bin, "y": [0, 0, 1, 1],
            "dtype": "uint8", "alpha": 1.0, "fit_intercept": True, "neg_label": -1, "pos_label": 1,
        }),
        ("RidgeClassifier multiclass uint64 predict", True, {
            "family": "ridge", "fn": "predict", "X": X_mc, "y": [0, 0, 1, 1, 2, 2],
            "dtype": "uint64", "alpha": 1.0, "fit_intercept": True, "neg_label": -1, "pos_label": 1,
        }),
        ("RidgeClassifierCV multiclass uint16 score", True, {
            "family": "ridge_cv", "fn": "score", "X": X_mc, "y": [0, 0, 1, 1, 2, 2],
            "dtype": "uint16", "alpha": 1.0, "fit_intercept": True, "neg_label": -1, "pos_label": 1,
        }),
        ("LabelBinarizer(neg_label=-1) uint32 transform", True, {
            "family": "label_binarizer", "fn": "transform", "X": X_mc, "y": [0, 0, 1, 1, 2, 2],
            "dtype": "uint32", "alpha": 1.0, "fit_intercept": True, "neg_label": -1, "pos_label": 1,
        }),
        ("label_binarize(neg_label=-1) uint8 binary", True, {
            "family": "label_binarize", "fn": "label_binarize", "X": X_bin, "y": [0, 0, 1, 1],
            "dtype": "uint8", "alpha": 1.0, "fit_intercept": True, "neg_label": -1, "pos_label": 1,
        }),
        ("RidgeClassifier binary int64 signed", False, {
            "family": "ridge", "fn": "decision_function", "X": X_bin, "y": [0, 0, 1, 1],
            "dtype": "int64", "alpha": 1.0, "fit_intercept": True, "neg_label": -1, "pos_label": 1,
        }),
        ("LabelBinarizer default neg_label=0 on uint8", False, {
            "family": "label_binarizer", "fn": "fit_transform", "X": X_bin, "y": [0, 0, 1, 1],
            "dtype": "uint8", "alpha": 1.0, "fit_intercept": True, "neg_label": 0, "pos_label": 1,
        }),
        ("RidgeClassifierCV multiclass int32 predict", False, {
            "family": "ridge_cv", "fn": "predict", "X": X_mc, "y": [0, 0, 1, 1, 2, 2],
            "dtype": "int32", "alpha": 1.0, "fit_intercept": True, "neg_label": -1, "pos_label": 1,
        }),
    ]


def _solve_linear(A, b):
    d = len(b)
    M = [A[i][:] + [b[i]] for i in range(d)]
    for col in range(d):
        piv = max(range(col, d), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [v / pv for v in M[col]]
        for r in range(d):
            if r != col:
                fac = M[r][col]
                M[r] = [M[r][j] - fac * M[col][j] for j in range(d + 1)]
    return [M[i][d] for i in range(d)]


def observed(p):
    import numpy as np
    from sklearn.linear_model import RidgeClassifier, RidgeClassifierCV
    from sklearn.preprocessing import LabelBinarizer, label_binarize

    dt_name = p["dtype"]
    if dt_name == "list":
        y_in = list(p["y"])
    else:
        y_in = np.asarray(p["y"], dtype=getattr(np, dt_name))

    fam = p["family"]
    y_eval_raw = p.get("y_eval") or p["y"]
    y_eval = list(y_eval_raw) if dt_name == "list" else np.asarray(y_eval_raw, dtype=getattr(np, dt_name))
    if fam == "label_binarize":
        classes = sorted(set(p["y"]))
        out = label_binarize(y_eval, classes=classes, neg_label=p["neg_label"], pos_label=p["pos_label"])
        return [float(v) for v in out.ravel()]
    if fam == "label_binarizer":
        lb = LabelBinarizer(neg_label=p["neg_label"], pos_label=p["pos_label"])
        out = lb.fit_transform(y_in) if p["fn"] == "fit_transform" else lb.fit(y_in).transform(y_eval)
        return [float(v) for v in out.ravel()]

    X = np.asarray(p["X"], dtype=np.float64)
    if fam == "ridge":
        clf = RidgeClassifier(alpha=p["alpha"], fit_intercept=p["fit_intercept"]).fit(X, y_in)
    else:
        clf = RidgeClassifierCV(alphas=[p["alpha"]], fit_intercept=p["fit_intercept"]).fit(X, y_in)

    fn = p["fn"]
    if fn == "fit":
        return [float(v) for v in clf.coef_.ravel()]
    if fn == "decision_function":
        return [float(v) for v in clf.decision_function(X).ravel()]
    if fn == "predict":
        return [float(v) for v in clf.predict(X)]
    return [float(clf.score(X, y_in))]


def expected(p):
    fam = p["family"]
    y = p["y"]
    classes = sorted(set(y))
    k = len(classes)

    if fam in ("label_binarize", "label_binarizer"):
        neg, pos = float(p["neg_label"]), float(p["pos_label"])
        y_ev = p["y"] if (fam == "label_binarizer" and p["fn"] == "fit_transform") else (p.get("y_eval") or p["y"])
        if k == 2:
            return [pos if v == classes[1] else neg for v in y_ev]
        return [pos if v == c else neg for v in y_ev for c in classes]

    X = p["X"]
    n, d = len(X), len(X[0])
    alpha = float(p["alpha"])
    fi = p["fit_intercept"]
    if fi:
        mx = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
        Xc = [[X[i][j] - mx[j] for j in range(d)] for i in range(n)]
    else:
        mx = [0.0] * d
        Xc = [row[:] for row in X]

    A = [
        [sum(Xc[i][r] * Xc[i][c] for i in range(n)) + (alpha if r == c else 0.0) for c in range(d)]
        for r in range(d)
    ]
    targets = [[1.0 if v == classes[1] else -1.0 for v in y]] if k == 2 else [
        [1.0 if v == c else -1.0 for v in y] for c in classes
    ]

    coefs = []
    intercepts = []
    for t in targets:
        mt = (sum(t) / n) if fi else 0.0
        tc = [v - mt for v in t]
        rhs = [sum(Xc[i][j] * tc[i] for i in range(n)) for j in range(d)]
        w = _solve_linear(A, rhs)
        ic = (mt - sum(w[j] * mx[j] for j in range(d))) if fi else 0.0
        coefs.append(w)
        intercepts.append(ic)

    fn = p["fn"]
    if fn == "fit":
        return [v for w in coefs for v in w]

    scores = [
        [intercepts[m] + sum(X[i][j] * coefs[m][j] for j in range(d)) for m in range(len(targets))]
        for i in range(n)
    ]
    if fn == "decision_function":
        return [s[0] for s in scores] if k == 2 else [v for s in scores for v in s]

    preds = [
        (classes[1] if scores[i][0] > 0.0 else classes[0]) if k == 2
        else classes[max(range(k), key=lambda m: scores[i][m])]
        for i in range(n)
    ]
    if fn == "predict":
        return [float(v) for v in preds]
    acc = sum(1.0 for pr, yi in zip(preds, y) if pr == yi) / n
    return [acc]


def same(a, b):
    return len(a) == len(b) and all(abs(x - y) <= 1e-4 * max(1.0, abs(y)) for x, y in zip(a, b))
