"""scipy.stats.mstats.pearsonr must use the common mask of x and y (gh-3645)."""
import math


def cases():
    return [
        ("issue example, masks on different indices", True,
         {"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [9.0, 8.0, 7.0, 6.0, 5.0],
          "mx": [0, 1, 0, 0, 0], "my": [0, 0, 1, 0, 0], "dtype": "float64", "shape": [5]}),
        ("one element masked only in y, plain x", True,
         {"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
          "mx": None, "my": [0, 0, 0, 1, 0, 0], "dtype": "float64", "shape": [6]}),
        ("2D arrays with misaligned masks", True,
         {"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y": [9.0, 8.0, 7.0, 6.0, 5.0, 4.0],
          "mx": [0, 1, 0, 0, 0, 0], "my": [0, 0, 1, 0, 0, 0], "dtype": "float64", "shape": [3, 2]}),
        ("constant on shared pairs but varying on own unmasked entries", True,
         {"x": [5.0, 5.0, 5.0, 9.0, 1.0], "y": [1.0, 2.0, 4.0, 8.0, 20.0],
          "mx": [0, 0, 0, 0, 1], "my": [0, 0, 0, 1, 0], "dtype": "float64", "shape": [5]}),
        ("identical masks", False,
         {"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [9.0, 8.0, 7.0, 6.0, 5.0],
          "mx": [0, 1, 0, 0, 0], "my": [0, 1, 0, 0, 0], "dtype": "float64", "shape": [5]}),
        ("no masks at all", False,
         {"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [2.0, 1.0, 4.0, 3.0, 6.0],
          "mx": None, "my": None, "dtype": "float64", "shape": [5]}),
        ("masked in both at the same indices", False,
         {"x": [3.0, 1.0, 4.0, 1.0, 5.0, 9.0], "y": [2.0, 7.0, 1.0, 8.0, 2.0, 8.0],
          "mx": [0, 1, 0, 0, 1, 0], "my": [0, 1, 0, 0, 1, 0], "dtype": "float64", "shape": [6]}),
    ]


def observed(p):
    import numpy as np
    from scipy.stats import mstats

    shape_x = tuple(p.get("shape", [len(p["x"])]))
    shape_y = tuple(p.get("shape_y", shape_x))
    dtype = p.get("dtype", "float64")
    x_arr = np.asarray(p["x"], dtype=dtype).reshape(shape_x)
    y_arr = np.asarray(p["y"], dtype=dtype).reshape(shape_y)
    x = np.ma.masked_array(x_arr, mask=np.asarray(p["mx"], dtype=bool).reshape(shape_x)) if p["mx"] is not None else x_arr
    y = np.ma.masked_array(y_arr, mask=np.asarray(p["my"], dtype=bool).reshape(shape_y)) if p["my"] is not None else y_arr
    r, pv = mstats.pearsonr(x, y)
    return [float(r), float(pv)]


def expected(p):
    # Pairwise-complete Pearson's r and two-sided Student-t p-value on entries
    # unmasked in both x and y.
    mx_list = p["mx"] if p["mx"] is not None else [0] * len(p["x"])
    my_list = p["my"] if p["my"] is not None else [0] * len(p["y"])
    xs, ys = [], []
    for xi, yi, mxi, myi in zip(p["x"], p["y"], mx_list, my_list):
        if not mxi and not myi:
            xs.append(float(xi))
            ys.append(float(yi))
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    sxx = sum((a - mx) ** 2 for a in xs)
    syy = sum((b - my) ** 2 for b in ys)
    if sxx == 0.0 or syy == 0.0:
        return [float("nan"), float("nan")]
    r = max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))
    if abs(r) >= 1.0:
        pv = 0.0
    else:
        t = r * math.sqrt((n - 2) / (1.0 - r * r))
        df = n - 2
        z = df / (df + t * t)
        pv = _betainc(df / 2.0, 0.5, z)
    return [r, pv]


def _betainc(a, b, x):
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


def same(a, b):
    # Allow float32 single-precision rounding in pearsonr's mean and dot products
    # when inputs have dtype='float32'.
    if len(a) != len(b):
        return False
    for got, want in zip(a, b):
        if math.isnan(got) or math.isnan(want):
            if not (math.isnan(got) and math.isnan(want)):
                return False
        elif abs(got - want) > 1e-5 + 1e-5 * abs(want):
            return False
    return True
