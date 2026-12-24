import math
import random


def sample(rng):
    fn = rng.choice(["f1_score", "fbeta_score", "prfs", "classification_report"])
    if fn == "classification_report":
        average = "macro"
        beta = 1.0
    else:
        average = rng.choice(["binary", "macro", "weighted", "micro", None])
        beta = 1.0 if fn == "f1_score" else rng.choice([0.0, 0.5, 1.0, 2.0])
    zd = rng.choice([0, 1, "nan"])
    if average == "binary":
        n = rng.randint(2, 6)
        y_true = [rng.choice([0, 1]) for _ in range(n)]
        y_pred = [rng.choice([0, 1]) for _ in range(n)]
    else:
        n_classes = rng.choice([2, 3])
        n = rng.randint(3, 8)
        y_true = [rng.randrange(n_classes) for _ in range(n)]
        y_pred = [rng.randrange(n_classes) for _ in range(n)]
        if len(set(y_true) | set(y_pred)) < 2:
            y_true[0], y_pred[-1] = 0, 1
    return {
        "fn": fn,
        "y_true": y_true,
        "y_pred": y_pred,
        "average": average,
        "beta": beta,
        "zero_division": zd,
    }


def applies(p):
    zd = p["zero_division"]
    if zd == 0 or p["beta"] == 0.0:
        return False
    y_true, y_pred = p["y_true"], p["y_pred"]
    avg = p["average"]
    if avg == "micro":
        tp = sum(1 for t, q in zip(y_true, y_pred) if t == q)
        return tp == 0 and len(y_true) > 0
    labels = [1] if avg == "binary" else sorted(set(y_true) | set(y_pred))
    for c in labels:
        tp = sum(1 for t, q in zip(y_true, y_pred) if t == c and q == c)
        fp = sum(1 for t, q in zip(y_true, y_pred) if t != c and q == c)
        fn = sum(1 for t, q in zip(y_true, y_pred) if t == c and q != c)
        if tp != 0:
            continue
        if avg == "weighted" and fn == 0:
            continue
        if zd == 1 and fp > 0 and fn > 0:
            return True
        if zd == "nan" and (fp > 0 or fn > 0):
            return True
    return False


def workaround(p):
    import numpy as np
    from sklearn.metrics import multilabel_confusion_matrix

    zd = float("nan") if p["zero_division"] == "nan" else float(p["zero_division"])
    y_true, y_pred = p["y_true"], p["y_pred"]
    avg, beta = p["average"], p["beta"]
    labels = [1] if avg == "binary" else sorted(set(y_true) | set(y_pred))
    mcm = multilabel_confusion_matrix(y_true, y_pred, labels=labels)
    tp = mcm[:, 1, 1].astype(float)
    fp = mcm[:, 0, 1].astype(float)
    fn = mcm[:, 1, 0].astype(float)
    if avg == "micro":
        tp = np.array([tp.sum()])
        fp = np.array([fp.sum()])
        fn = np.array([fn.sum()])
    if beta == 0.0:
        denom = tp + fp
        scores = np.where(denom == 0, zd, tp / np.where(denom == 0, 1.0, denom))
    else:
        b2 = beta * beta
        denom = (1.0 + b2) * tp + b2 * fn + fp
        scores = np.where(denom == 0, zd, (1.0 + b2) * tp / np.where(denom == 0, 1.0, denom))
    if avg in ("binary", "micro"):
        v = float(scores[0])
        return "nan" if math.isnan(v) else v
    if avg is None:
        return ["nan" if math.isnan(float(v)) else float(v) for v in scores]
    if avg == "macro":
        mask = ~np.isnan(scores)
        v = float(np.mean(scores[mask])) if mask.any() else float("nan")
        return "nan" if math.isnan(v) else v
    weights = tp + fn
    mask = ~np.isnan(scores)
    w_sum = float(weights[mask].sum())
    v = float((scores[mask] * weights[mask]).sum() / w_sum) if w_sum > 0 else float("nan")
    return "nan" if math.isnan(v) else v
