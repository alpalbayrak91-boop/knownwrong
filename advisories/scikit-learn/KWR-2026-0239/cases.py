"""NMI must be 0 when exactly one labelling is constant; affected releases can return >1, NaN, or nonzero noise."""
import math


def cases():
    return [
        ("469 samples, min average returns 3.9921875", True,
         {"n": 469, "ones_at": [0], "average_method": "min", "x_const": True}),
        ("500 samples, geometric average returns 3.9921875", True,
         {"n": 500, "ones_at": [0], "average_method": "geometric", "x_const": True}),
        ("469 samples, arithmetic average returns nonzero residual", True,
         {"n": 469, "ones_at": [0], "average_method": "arithmetic", "x_const": True}),
        ("both constant labellings return 1.0", False,
         {"n": 469, "ones_at": [], "average_method": "min", "x_const": True}),
        ("identical nonconstant labellings return 1.0", False,
         {"n": 469, "ones_at": [0], "average_method": "geometric", "x_const": False, "x_matches_y": True}),
        ("two nonconstant labellings", False,
         {"n": 40, "ones_at": [0, 1, 2, 3, 4], "average_method": "arithmetic", "x_const": False, "x_ones_at": [0, 1, 5, 6]}),
    ]


def _build_xy(p):
    n = p["n"]
    y = [0] * n
    for i in p["ones_at"]:
        y[i] = 1
    if p.get("x_const", True):
        x = [0] * n
    elif p.get("x_matches_y"):
        x = y.copy()
    else:
        x = [0] * n
        for i in p.get("x_ones_at", []):
            x[i] = 1
    if p.get("swap", False):
        x, y = y, x
    return x, y


def observed(p):
    from sklearn.metrics import normalized_mutual_info_score

    x, y = _build_xy(p)
    return float(normalized_mutual_info_score(x, y, average_method=p.get("average_method", "arithmetic")))


def expected(p):
    x, y = _build_xy(p)
    n = len(x)
    ux = len(set(x))
    uy = len(set(y))
    if ux == 1 and uy == 1:
        return 1.0
    if ux == 1 or uy == 1:
        return 0.0

    # Exact NMI from contingency table in pure stdlib
    cx = {}
    cy = {}
    cxy = {}
    for a, b in zip(x, y):
        cx[a] = cx.get(a, 0) + 1
        cy[b] = cy.get(b, 0) + 1
        cxy[(a, b)] = cxy.get((a, b), 0) + 1

    hx = -sum((v / n) * math.log(v / n) for v in cx.values())
    hy = -sum((v / n) * math.log(v / n) for v in cy.values())
    mi = sum((v / n) * math.log((v * n) / (cx[a] * cy[b])) for (a, b), v in cxy.items())

    method = p.get("average_method", "arithmetic")
    if method == "min":
        norm = min(hx, hy)
    elif method == "geometric":
        norm = math.sqrt(hx * hy)
    elif method == "arithmetic":
        norm = 0.5 * (hx + hy)
    else:
        norm = max(hx, hy)
    return mi / norm
