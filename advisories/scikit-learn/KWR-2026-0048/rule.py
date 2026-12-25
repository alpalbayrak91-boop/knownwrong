import math


def sample(rng):
    fn = rng.choice(["f1_score", "fbeta_score", "prfs", "classification_report"])
    zd = rng.choice([0, 1, 1.0, "nan"])
    if fn in ("f1_score", "classification_report"):
        beta = 1.0
    else:
        beta = rng.choice([0.0, 1e-5, 5e-5, 1e-4, 2e-4, 0.25, 0.5, 1.0, 2.0, 4.0])

    k = rng.choice([2, 3, 4])
    if fn == "classification_report":
        avg = "macro"
    elif k == 2:
        avg = rng.choice(["binary", "micro", "macro", "weighted", None])
    else:
        avg = rng.choice(["micro", "macro", "weighted", None])

    n = rng.randint(3, 11)
    mode = rng.randint(0, 4)
    if mode == 0:
        y_true = [rng.randint(0, k - 1) for _ in range(n)]
        y_pred = [rng.randint(0, k - 1) for _ in range(n)]
    elif mode == 1:
        c = 1 if avg == "binary" else rng.randint(0, k - 1)
        other = 0 if c != 0 else 1
        y_true = [c, other] + [rng.randint(0, k - 1) for _ in range(n - 2)]
        y_pred = [other if t == c else (c if i == 1 else rng.randint(0, k - 1)) for i, t in enumerate(y_true)]
        for i in range(len(y_pred)):
            if y_true[i] == c and y_pred[i] == c:
                y_pred[i] = other
    elif mode == 2:
        c = 1 if avg == "binary" else rng.randint(0, k - 1)
        other = 0 if c != 0 else 1
        y_true = [c] + [rng.randint(0, k - 1) for _ in range(n - 1)]
        if all(t == c for t in y_true):
            y_true[-1] = other
        allowed = [x for x in range(k) if x != c]
        y_pred = [rng.choice(allowed) for _ in range(n)]
    elif mode == 3:
        c = 1 if avg == "binary" else rng.randint(0, k - 1)
        allowed = [x for x in range(k) if x != c]
        y_true = [rng.choice(allowed) for _ in range(n)]
        y_pred = list(y_true)
        y_pred[0] = c
    else:
        if avg == "binary" and rng.random() < 0.5:
            y_true = [0] * n
            y_pred = [0] * n
        else:
            y_true = [rng.randint(0, k - 1) for _ in range(n)]
            y_pred = list(y_true)

    return {
        "fn": fn,
        "y_true": y_true,
        "y_pred": y_pred,
        "average": avg,
        "beta": beta,
        "zero_division": zd,
    }


def applies(p):
    zd = p["zero_division"]
    beta = p["beta"]
    if zd == 0 or beta == 0.0 or math.isinf(beta):
        return False
    y_true, y_pred = p["y_true"], p["y_pred"]
    avg = p["average"]
    if avg == "micro":
        tp = sum(1 for t, q in zip(y_true, y_pred) if t == q)
        return tp == 0 and len(y_true) > 0
    labels = [1] if avg == "binary" else sorted(set(y_true) | set(y_pred))
    tiny_beta = (beta * beta) <= 1e-8
    for c in labels:
        tp = sum(1 for t, q in zip(y_true, y_pred) if t == c and q == c)
        fp = sum(1 for t, q in zip(y_true, y_pred) if t != c and q == c)
        fn = sum(1 for t, q in zip(y_true, y_pred) if t == c and q != c)
        if tp != 0:
            continue
        if avg == "weighted" and fn == 0:
            continue
        if zd == 1 and fn > 0 and (fp > 0 or tiny_beta):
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
