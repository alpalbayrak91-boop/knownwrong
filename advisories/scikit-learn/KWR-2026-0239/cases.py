"""NMI and AMI must be 0 when exactly one labelling is constant; affected releases can exceed 1 or return nonzero noise."""
import math


def cases():
    return [
        ("NMI 469 samples, min average returns 3.9921875", True,
         {"fn": "nmi", "n": 469, "ones_at": [0], "average_method": "min", "x_const": True}),
        ("NMI 469 samples, geometric average returns 3.9921875", True,
         {"fn": "nmi", "n": 469, "ones_at": [0], "average_method": "geometric", "x_const": True}),
        ("NMI 469 samples, arithmetic average returns nonzero residual", True,
         {"fn": "nmi", "n": 469, "ones_at": [0], "average_method": "arithmetic", "x_const": True}),
        ("AMI 469 samples, min average exceeds 1.0", True,
         {"fn": "ami", "n": 469, "ones_at": [0], "average_method": "min", "x_const": True}),
        ("both constant labellings return 1.0", False,
         {"fn": "nmi", "n": 469, "ones_at": [], "average_method": "min", "x_const": True}),
        ("AMI both constant labellings return 1.0", False,
         {"fn": "ami", "n": 469, "ones_at": [], "average_method": "geometric", "x_const": True}),
        ("identical nonconstant labellings return 1.0", False,
         {"fn": "nmi", "n": 469, "ones_at": [0], "average_method": "geometric", "x_const": False, "x_matches_y": True}),
        ("two nonconstant labellings", False,
         {"fn": "ami", "n": 40, "ones_at": [0, 1, 2, 3, 4], "average_method": "arithmetic", "x_const": False, "x_ones_at": [0, 1, 5, 6]}),
    ]


def same(a, b):
    # Fixed releases (1.1.0+) still leave ~1.4e-15 float64 log-sum cancellation on independent non-constant tables,
    # whereas constant-label arithmetic/max residuals on affected releases are >= 1e-13 (and min/geometric > 1.0).
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-14)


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
    from sklearn.metrics import adjusted_mutual_info_score, normalized_mutual_info_score

    x, y = _build_xy(p)
    method = p.get("average_method", "arithmetic")
    if p.get("fn", "nmi") == "ami":
        return float(adjusted_mutual_info_score(x, y, average_method=method))
    return float(normalized_mutual_info_score(x, y, average_method=method))


def _gen_avg(hx, hy, method):
    if method == "min":
        return min(hx, hy)
    if method == "geometric":
        return math.sqrt(hx * hy)
    if method == "arithmetic":
        return 0.5 * (hx + hy)
    return max(hx, hy)


def expected(p):
    x, y = _build_xy(p)
    n = len(x)
    ux = len(set(x))
    uy = len(set(y))
    if ux == 1 and uy == 1:
        return 1.0
    if ux == 1 or uy == 1:
        return 0.0

    cx, cy, cxy = {}, {}, {}
    for a, b in zip(x, y):
        cx[a] = cx.get(a, 0) + 1
        cy[b] = cy.get(b, 0) + 1
        cxy[(a, b)] = cxy.get((a, b), 0) + 1

    hx = -sum((v / n) * math.log(v / n) for v in cx.values())
    hy = -sum((v / n) * math.log(v / n) for v in cy.values())
    mi = sum((v / n) * math.log((v * n) / (cx[a] * cy[b])) for (a, b), v in cxy.items())
    norm = _gen_avg(hx, hy, p.get("average_method", "arithmetic"))

    if p.get("fn", "nmi") != "ami":
        return mi / norm

    lg = math.lgamma
    emi = 0.0
    ln_n = lg(n + 1)
    for ai in cx.values():
        ln_a = lg(ai + 1) + lg(n - ai + 1)
        for bj in cy.values():
            ln_b = lg(bj + 1) + lg(n - bj + 1)
            lo = max(1, ai + bj - n)
            hi = min(ai, bj)
            for nij in range(lo, hi + 1):
                log_p = ln_a + ln_b - ln_n - lg(nij + 1) - lg(ai - nij + 1) - lg(bj - nij + 1) - lg(n - ai - bj + nij + 1)
                emi += (nij / n) * math.log((n * nij) / (ai * bj)) * math.exp(log_p)
    eps = 2.220446049250313e-16
    denom = norm - emi
    if denom < 0.0:
        denom = min(denom, -eps)
    else:
        denom = max(denom, eps)
    return (mi - emi) / denom
