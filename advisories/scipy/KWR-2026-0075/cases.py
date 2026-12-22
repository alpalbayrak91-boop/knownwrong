"""scipy.stats.mstats.pearsonr must use the common mask of x and y (gh-3645)."""
import math


def cases():
    return [
        ("issue example, masks on different indices", True,
         {"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [9.0, 8.0, 7.0, 6.0, 5.0],
          "mx": [0, 1, 0, 0, 0], "my": [0, 0, 1, 0, 0]}),
        ("one element masked only in y", True,
         {"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
          "mx": [0, 0, 0, 0, 0, 0], "my": [0, 0, 0, 1, 0, 0]}),
        ("two misaligned masks", True,
         {"x": [3.0, 1.0, 4.0, 1.0, 5.0, 9.0], "y": [2.0, 7.0, 1.0, 8.0, 2.0, 8.0],
          "mx": [0, 1, 0, 0, 0, 0], "my": [0, 0, 0, 0, 1, 0]}),
        ("identical masks", False,
         {"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [9.0, 8.0, 7.0, 6.0, 5.0],
          "mx": [0, 1, 0, 0, 0], "my": [0, 1, 0, 0, 0]}),
        ("no masks at all", False,
         {"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [2.0, 1.0, 4.0, 3.0, 6.0],
          "mx": [0, 0, 0, 0, 0], "my": [0, 0, 0, 0, 0]}),
        ("masked in both at the same index plus one shared", False,
         {"x": [3.0, 1.0, 4.0, 1.0, 5.0, 9.0], "y": [2.0, 7.0, 1.0, 8.0, 2.0, 8.0],
          "mx": [0, 1, 0, 0, 1, 0], "my": [0, 1, 0, 0, 1, 0]}),
    ]


def observed(p):
    import numpy as np
    from scipy.stats import mstats
    x = np.ma.masked_array(p["x"], mask=p["mx"])
    y = np.ma.masked_array(p["y"], mask=p["my"])
    r, pv = mstats.pearsonr(x, y)
    return [float(r), float(pv)]


def expected(p):
    # The intended behaviour (stated in gh-3645 and the mstats docs) is that
    # mstats.pearsonr(x, y) equals stats.pearsonr on the pairwise-complete data:
    # drop every index masked in x OR in y, then compute Pearson's r and the
    # two-sided p-value from the t statistic t = r * sqrt((n-2)/(1-r^2)).
    xs, ys = [], []
    for xi, yi, mxi, myi in zip(p["x"], p["y"], p["mx"], p["my"]):
        if not mxi and not myi:
            xs.append(xi)
            ys.append(yi)
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    sxx = sum((a - mx) ** 2 for a in xs)
    syy = sum((b - my) ** 2 for b in ys)
    r = sxy / math.sqrt(sxx * syy)
    if abs(r) >= 1.0:
        pv = 0.0
    else:
        t = r * math.sqrt((n - 2) / (1 - r * r))
        # two-sided p-value of Student's t with n-2 degrees of freedom, via the
        # regularized incomplete beta function I_{df/(df+t^2)}(df/2, 1/2)
        df = n - 2
        z = df / (df + t * t)
        pv = _betainc(df / 2.0, 0.5, z)
    return [r, pv]


def _betainc(a, b, x):
    # Continued fraction for the regularized incomplete beta function
    # (Lentz's method), standard in numerical analysis texts.
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1 - x) - lbeta)
    if x < (a + 1) / (a + b + 2):
        return front * _cf(a, b, x) / a
    return 1.0 - front * _cf(b, a, 1 - x) / b


def _cf(a, b, x):
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        num = m * (b - m) * x / ((a + m2 - 1) * (a + m2))
        d = 1.0 + num * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + num / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        num = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1))
        d = 1.0 + num * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + num / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h
