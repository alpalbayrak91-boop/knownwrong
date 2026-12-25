import random


UNSIGNED_DTYPES = ("uint8", "uint16", "uint32", "uint64")


def sample(rng: random.Random):
    dtype = rng.choice(["uint8", "uint16", "uint32", "uint64", "int8", "int32", "int64", "list"])
    family = rng.choice(["ridge", "ridge_cv", "label_binarizer", "label_binarize"])
    k = rng.choice([2, 2, 3, 4])
    palette = rng.choice([[0, 1, 2, 3], [1, 2, 3, 4], [10, 20, 30, 40], [0, 255, 100, 200]])
    if dtype == "int8" and 255 in palette:
        palette = [0, 1, 2, 3]
    base_labels = palette[:k]

    imbalanced = (k == 2) and (rng.random() < 0.25)
    y = []
    X = []
    d = max(2, k)
    for idx, lbl in enumerate(base_labels):
        if imbalanced:
            cnt = 2 if idx == 0 else 8
            spread = 1.2
            shift = -0.35 if idx == 0 else 0.35
        else:
            cnt = rng.randint(2, 4)
            spread = 0.35
            shift = 4.0 if idx > 0 or k > 2 else -4.0
        for _ in range(cnt):
            y.append(lbl)
            row = [round(rng.uniform(-spread, spread), 3) for _ in range(d)]
            row[min(idx, d - 1)] += shift
            X.append(row)

    alpha = rng.choice([0.1, 0.5, 1.0, 2.0, 15.0])
    fi = rng.choice([True, False])
    y_eval = None

    if family in ("ridge", "ridge_cv"):
        fn = rng.choice(["fit", "decision_function", "predict", "score"])
        neg_label, pos_label = -1, 1
    elif family == "label_binarizer":
        fn = rng.choice(["fit_transform", "transform"])
        neg_label, pos_label = rng.choice([(-1, 1), (-2, 2), (-2, -1), (0, 1), (1, 2)])
        if fn == "transform" and rng.random() < 0.35:
            y_eval = [base_labels[0], base_labels[0]]
    else:
        fn = "label_binarize"
        neg_label, pos_label = rng.choice([(-1, 1), (-2, 1), (-2, -1), (0, 1), (1, 2)])
        if rng.random() < 0.35:
            y_eval = [base_labels[0], base_labels[0]]

    return {
        "family": family,
        "fn": fn,
        "X": X,
        "y": y,
        "y_eval": y_eval,
        "dtype": dtype,
        "alpha": alpha,
        "fit_intercept": fi,
        "neg_label": neg_label,
        "pos_label": pos_label,
    }


def applies(p):
    if p["dtype"] not in UNSIGNED_DTYPES or len(set(p["y"])) < 2:
        return False
    if p["family"] in ("ridge", "ridge_cv"):
        return True
    return p["neg_label"] < 0


def workaround(p):
    import numpy as np
    from sklearn.linear_model import RidgeClassifier, RidgeClassifierCV
    from sklearn.preprocessing import LabelBinarizer, label_binarize

    y_signed = np.asarray(p["y"], dtype=np.int64)
    y_eval_signed = np.asarray(p.get("y_eval") or p["y"], dtype=np.int64)
    fam = p["family"]
    if fam == "label_binarize":
        classes = sorted(set(p["y"]))
        out = label_binarize(y_eval_signed, classes=classes, neg_label=p["neg_label"], pos_label=p["pos_label"])
        return [float(v) for v in out.ravel()]
    if fam == "label_binarizer":
        lb = LabelBinarizer(neg_label=p["neg_label"], pos_label=p["pos_label"])
        out = lb.fit_transform(y_signed) if p["fn"] == "fit_transform" else lb.fit(y_signed).transform(y_eval_signed)
        return [float(v) for v in out.ravel()]

    X = np.asarray(p["X"], dtype=np.float64)
    if fam == "ridge":
        clf = RidgeClassifier(alpha=p["alpha"], fit_intercept=p["fit_intercept"]).fit(X, y_signed)
    else:
        clf = RidgeClassifierCV(alphas=[p["alpha"]], fit_intercept=p["fit_intercept"]).fit(X, y_signed)

    fn = p["fn"]
    if fn == "fit":
        return [float(v) for v in clf.coef_.ravel()]
    if fn == "decision_function":
        return [float(v) for v in clf.decision_function(X).ravel()]
    if fn == "predict":
        return [float(v) for v in clf.predict(X)]
    return [float(clf.score(X, y_signed))]
