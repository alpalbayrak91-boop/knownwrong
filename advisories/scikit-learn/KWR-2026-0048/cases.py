"""sklearn.metrics.f1_score with zero_division=1 returns 1.0 for a class with TP=0, FP>0 and FN>0."""


def cases():
    return [
        ("binary, swapped labels", True, {"y_true": [0, 1], "y_pred": [1, 0], "average": "binary"}),
        ("binary, class 1 present and predicted, never correct", True, {"y_true": [0, 0, 1], "y_pred": [1, 1, 0], "average": "binary"}),
        ("macro, class 1 present and predicted, never correct", True, {"y_true": [0, 1, 1], "y_pred": [1, 0, 0], "average": "macro"}),
        ("binary, perfect prediction", False, {"y_true": [0, 1], "y_pred": [0, 1], "average": "binary"}),
        ("binary, class 1 present but never predicted (FP=0)", False, {"y_true": [0, 1], "y_pred": [0, 0], "average": "binary"}),
        ("binary, class 1 predicted but never present (FN=0)", False, {"y_true": [0, 0], "y_pred": [0, 1], "average": "binary"}),
        ("binary, all zeros (true division by zero)", False, {"y_true": [0, 0], "y_pred": [0, 0], "average": "binary"}),
    ]


def observed(p):
    from sklearn.metrics import f1_score
    return float(f1_score(p["y_true"], p["y_pred"], average=p["average"], zero_division=1))


def expected(p):
    # F1 for a class is 2*TP / (2*TP + FP + FN). The denominator is zero only when the class
    # has no true positives, no false positives and no false negatives; only then does
    # zero_division=1 apply. Otherwise the ratio is well defined and equals 0 when TP == 0.
    y_true, y_pred = p["y_true"], p["y_pred"]
    labels = sorted(set(y_true) | set(y_pred))
    scores = []
    for c in labels:
        tp = sum(1 for t, q in zip(y_true, y_pred) if t == c and q == c)
        fp = sum(1 for t, q in zip(y_true, y_pred) if t != c and q == c)
        fn = sum(1 for t, q in zip(y_true, y_pred) if t == c and q != c)
        denom = 2 * tp + fp + fn
        scores.append(1.0 if denom == 0 else 2.0 * tp / denom)
    if p["average"] == "macro":
        return sum(scores) / len(scores)
    # binary average: score of the positive class, label 1. When label 1 is absent from
    # both y_true and y_pred (all zeros), the positive class has TP=FP=FN=0, so the
    # zero_division=1 rule gives 1.0.
    if 1 not in labels:
        return 1.0
    return scores[labels.index(1)]
