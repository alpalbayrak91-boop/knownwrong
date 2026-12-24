"""levene and fligner with center='trimmed' must trim only the center, not the observations.

Affected releases trim every sample at both ends and then run the whole test (deviations, ranks, degrees of freedom) on
the reduced samples. The correct test uses every observation; only the location estimate of each sample, the mean of
the observations left after cutting int(proportiontocut * n) at each end, is computed after trimming.
"""
import math
from statistics import NormalDist

DEFAULT_CUT = 0.05          # proportiontocut when it is not given


def cases():
    # With 10 values and proportiontocut=0.2, two values are cut from each end when computing the trimmed mean.
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    b = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 20.0]
    c = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5]
    d = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 30.0]
    return [
        ("levene, trimmed, two samples", True,
         {"func": "levene", "samples": [a, b], "center": "trimmed", "proportiontocut": 0.2}),
        ("levene, trimmed, three samples", True,
         {"func": "levene", "samples": [a, b, c], "center": "trimmed", "proportiontocut": 0.2}),
        ("levene, trimmed, outlier sample", True,
         {"func": "levene", "samples": [a, d], "center": "trimmed", "proportiontocut": 0.2}),
        ("fligner, trimmed, two samples", True,
         {"func": "fligner", "samples": [a, b], "center": "trimmed", "proportiontocut": 0.2}),
        ("fligner, trimmed, three samples", True,
         {"func": "fligner", "samples": [a, b, c], "center": "trimmed", "proportiontocut": 0.2}),
        ("levene, trimmed, default cut, 20 observations", True,
         {"func": "levene", "samples": [a + c, b + d], "center": "trimmed", "proportiontocut": None}),
        ("levene, mean is not trimmed", False,
         {"func": "levene", "samples": [a, b], "center": "mean", "proportiontocut": 0.2}),
        ("levene, median is not trimmed", False,
         {"func": "levene", "samples": [a, b], "center": "median", "proportiontocut": 0.2}),
        ("fligner, median is not trimmed", False,
         {"func": "fligner", "samples": [a, b], "center": "median", "proportiontocut": 0.2}),
        # floor(0.05 * 10) is zero, so no observations are cut and the old and fixed algorithms coincide.
        ("levene, trimmed option but zero values cut", False,
         {"func": "levene", "samples": [a, b], "center": "trimmed", "proportiontocut": 0.05}),
        ("fligner, trimmed option but zero values cut", False,
         {"func": "fligner", "samples": [a, b], "center": "trimmed", "proportiontocut": None}),
    ]


def _trimmed_mean(x, proportiontocut):
    # trim_mean removes int(proportiontocut * n) values from each end of the sorted sample and averages the rest.
    n = len(x)
    k = int(proportiontocut * n)
    remaining = sorted(x)[k:n - k]
    return math.fsum(remaining) / len(remaining)


def _center(x, center, proportiontocut):
    if center == "trimmed":
        return _trimmed_mean(x, DEFAULT_CUT if proportiontocut is None else proportiontocut)
    if center == "median":
        s = sorted(x)
        n = len(s)
        return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    return math.fsum(x) / len(x)


def _betacf(a, b, x):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 10000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return h


def _betainc(a, b, x):
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _f_sf(w, d1, d2):
    return _betainc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * w))


def _gamma_upper(a, x):
    """Regularized upper incomplete gamma Q(a, x)."""
    if x <= 0:
        return 1.0
    if x < a + 1:
        term = total = 1.0 / a
        n = 0
        while abs(term) > abs(total) * 1e-17:
            n += 1
            term *= x / (a + n)
            total += term
        return 1.0 - total * math.exp(-x + a * math.log(x) - math.lgamma(a))
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = d if abs(d) > tiny else tiny
        c = b + an / c
        c = c if abs(c) > tiny else tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def _levene(groups):
    k = len(groups)
    n_i = [len(g) for g in groups]
    total = sum(n_i)
    means = [math.fsum(g) / len(g) for g in groups]
    grand = math.fsum(v for g in groups for v in g) / total
    numer = (total - k) * math.fsum(n * (m - grand) ** 2 for n, m in zip(n_i, means))
    within = math.fsum((v - m) ** 2 for g, m in zip(groups, means) for v in g)
    w = numer / ((k - 1.0) * within)
    return [w, _f_sf(w, k - 1, total - k)]


def _ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for t in range(i, j + 1):
            ranks[order[t]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def _fligner(groups):
    k = len(groups)
    n_i = [len(g) for g in groups]
    total = sum(n_i)
    flat = [v for g in groups for v in g]
    ranks = _ranks(flat)
    score = [NormalDist().inv_cdf(r / (2.0 * (total + 1.0)) + 0.5) for r in ranks]
    mean_all = sum(score) / total
    var = sum((s - mean_all) ** 2 for s in score) / (total - 1)
    start, stat = 0, 0.0
    for n in n_i:
        part = score[start:start + n]
        stat += n * (sum(part) / n - mean_all) ** 2
        start += n
    stat /= var
    return [stat, _gamma_upper((k - 1) / 2.0, stat / 2.0)]


def _samples(p):
    """The samples as the test sees them: columns of a 2-D array, or lists without their missing values."""
    return [[v for v in s if v is not None] for s in p["samples"]]


def expected(p):
    groups = []
    for s in _samples(p):
        c = _center(s, p["center"], p["proportiontocut"])
        # Crucially, this uses every observation, including those excluded while estimating a trimmed center.
        groups.append([abs(v - c) for v in s])
    return _levene(groups) if p["func"] == "levene" else _fligner(groups)


def observed(p):
    import numpy as np
    from scipy import stats

    fn = getattr(stats, p["func"])
    kw = {"center": p["center"]}
    if p["proportiontocut"] is not None:
        kw["proportiontocut"] = p["proportiontocut"]
    form = p.get("form", "lists")
    if form == "lists":
        args = [list(s) for s in p["samples"]]
    elif form == "arrays":
        args = [np.array(s, dtype=float) for s in p["samples"]]
    elif form == "columns":                 # samples as the columns of 2-D arrays, tested one column at a time
        args = [np.array(s, dtype=float).reshape(-1, 1) for s in p["samples"]]
    else:                                   # missing values, dropped by the test
        args = [np.array([float("nan") if v is None else v for v in s]) for s in p["samples"]]
        kw["nan_policy"] = "omit"
    r = fn(*args, **kw)
    return [float(np.ravel(r[0])[0]), float(np.ravel(r[1])[0])]


def same(a, b):
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-300)
