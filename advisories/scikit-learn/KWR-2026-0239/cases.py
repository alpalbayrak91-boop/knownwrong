"""NMI must be zero when exactly one labelling is constant; n=300 with one 1 exposes a nonzero residual."""


def cases():
    return [
        ("300 samples, single 1 at start", True,
         {"n": 300, "ones_at": [0]}),
        ("300 samples, single 1 in middle", True,
         {"n": 300, "ones_at": [150]}),
        ("300 samples, single 1 at end", True,
         {"n": 300, "ones_at": [299]}),
        ("301 samples, single 1: returns 0.0", False,
         {"n": 301, "ones_at": [0]}),
        ("300 samples, two adjacent 1s: returns 0.0", False,
         {"n": 300, "ones_at": [0, 1]}),
        ("identical nonconstant labellings", False,
         {"n": 300, "ones_at": [0], "x_matches_y": True}),
    ]


def observed(p):
    from sklearn.metrics import normalized_mutual_info_score

    y = [0] * p["n"]
    for i in p["ones_at"]:
        y[i] = 1
    x = y.copy() if p.get("x_matches_y") else [0] * p["n"]
    return float(normalized_mutual_info_score(x, y))


def expected(p):
    # Documented rule for the default arithmetic average:
    #     NMI = MI(X, Y) / mean(H(X), H(Y)).
    # Except in the last case, X is constant while Y is not. A constant variable
    # has H(X) = 0 and MI(X, Y) = 0, while H(Y) > 0, so NMI = 0 / (H(Y) / 2) = 0.
    if not p.get("x_matches_y"):
        return 0.0

    # Here X and Y are identical and nonconstant, so MI(X, Y) = H(X) = H(Y) > 0.
    # The arithmetic normalization therefore gives exactly 1.
    return 1.0
