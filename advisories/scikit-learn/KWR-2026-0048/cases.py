"""F-beta metrics with zero_division=1 or np.nan miscompute classes with TP=0 and FP+FN>0."""
import math


def cases():
    return [
        ("f1 binary, swapped labels, zd=1", True,
         {"fn": "f1_score", "y_true": [0, 1], "y_pred": [1, 0], "average": "binary", "beta": 1.0, "zero_division": 1}),
        ("fbeta macro, TP=0 FP=0 FN>0, zd=nan", True,
         {"fn": "fbeta_score", "y_true": [0, 1, 2], "y_pred": [0, 0, 2], "average": "macro", "beta": 0.5, "zero_division": "nan"}),
        ("prfs None, TP=0 FP>0 FN>0, zd=1", True,
         {"fn": "prfs", "y_true": [0, 1, 2], "y_pred": [1, 0, 2], "average": None, "beta": 2.0, "zero_division": 1}),
        ("classification_report macro, zd=1", True,
         {"fn": "classification_report", "y_true": [0, 1, 2], "y_pred": [1, 0, 2], "average": "macro", "beta": 1.0, "zero_division": 1}),
        ("f1 binary, zero_division=0", False,
         {"fn": "f1_score", "y_true": [0, 1], "y_pred": [1, 0], "average": "binary", "beta": 1.0, "zero_division": 0}),
        ("f1 binary, FP=0 FN>0 with zd=1", False,
         {"fn": "f1_score", "y_true": [0, 1], "y_pred": [0, 0], "average": "binary", "beta": 1.0, "zero_division": 1}),
        ("f1 binary, all zeros (true 0/0) with zd=1", False,
         {"fn": "f1_score", "y_true": [0, 0], "y_pred": [0, 0], "average": "binary", "beta": 1.0, "zero_division": 1}),
        ("fbeta beta=0.0 with zd=1", False,
         {"fn": "fbeta_score", "y_true": [0, 1], "y_pred": [1, 0], "average": "binary", "beta": 0.0, "zero_division": 1}),
    ]


def _zd(v):
    return float("nan") if v == "nan" else v


def _clean(x):
    if hasattr(x, "tolist"):
        x = x.tolist()
    if isinstance(x, list):
        return [_clean(v) for v in x]
    f = float(x)
    return "nan" if math.isnan(f) else f


def observed(p):
    from sklearn.metrics import (
        classification_report,
        f1_score,
        fbeta_score,
        precision_recall_fscore_support,
    )

    zd = _zd(p["zero_division"])
    fn = p["fn"]
    if fn == "f1_score":
        return _clean(f1_score(p["y_true"], p["y_pred"], average=p["average"], zero_division=zd))
    if fn == "fbeta_score":
        return _clean(fbeta_score(p["y_true"], p["y_pred"], beta=p["beta"], average=p["average"], zero_division=zd))
    if fn == "prfs":
        _, _, f, _ = precision_recall_fscore_support(
            p["y_true"], p["y_pred"], beta=p["beta"], average=p["average"], zero_division=zd
        )
        return _clean(f.tolist() if hasattr(f, "tolist") else f)
    rep = classification_report(p["y_true"], p["y_pred"], zero_division=zd, output_dict=True)
    return _clean(rep["macro avg"]["f1-score"])


def expected(p):
    # F_beta = (1 + beta^2) * TP / ((1 + beta^2)*TP + beta^2*FN + FP).
    # Only when the denominator is 0 does zero_division apply.
    y_true, y_pred = p["y_true"], p["y_pred"]
    beta = p["beta"]
    zd = _zd(p["zero_division"])
    avg = p["average"]
    labels = sorted(set(y_true) | set(y_pred))
    if avg == "binary":
        labels = [1]

    def fbeta_from_counts(tp, fp, fn):
        if beta == 0.0:
            denom = tp + fp
            return zd if denom == 0 else tp / denom
        b2 = beta * beta
        denom = (1.0 + b2) * tp + b2 * fn + fp
        return zd if denom == 0 else (1.0 + b2) * tp / denom

    if avg == "micro":
        tp = sum(1 for t, q in zip(y_true, y_pred) if t == q)
        fp = len(y_true) - tp
        fn = fp
        return _clean(fbeta_from_counts(tp, fp, fn))

    scores, supports = [], []
    for c in labels:
        tp = sum(1 for t, q in zip(y_true, y_pred) if t == c and q == c)
        fp = sum(1 for t, q in zip(y_true, y_pred) if t != c and q == c)
        fn = sum(1 for t, q in zip(y_true, y_pred) if t == c and q != c)
        scores.append(fbeta_from_counts(tp, fp, fn))
        supports.append(tp + fn)

    if avg == "binary":
        return _clean(scores[0])
    if avg is None:
        return _clean(scores)
    if avg == "macro":
        valid = [s for s in scores if not math.isnan(s)]
        return _clean(float("nan") if not valid else sum(valid) / len(valid))
    if avg == "weighted":
        pairs = [(s, w) for s, w in zip(scores, supports) if not math.isnan(s)]
        tot = sum(w for _, w in pairs)
        return _clean((0.0 if pairs else float("nan")) if tot == 0 else sum(s * w for s, w in pairs) / tot)
    raise ValueError(avg)
