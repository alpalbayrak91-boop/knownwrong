"""statsmodels lowess keeps reweighting after the robust residual scale collapses."""
import math


def cases():
    x = [float(i) for i in range(20)]
    step = [0.0] * 10 + [1.0] * 10
    quadratic = [1.0 + 0.05 * i + 0.01 * i * i for i in range(20)]
    return [
        ("step, it=2", True, {"x": x, "y": step, "frac": 2.0 / 3.0, "it": 2}),
        ("step, it=3", True, {"x": x, "y": step, "frac": 2.0 / 3.0, "it": 3}),
        ("step, it=4", True, {"x": x, "y": step, "frac": 2.0 / 3.0, "it": 4}),
        ("step, it=0: initial fit only", False,
         {"x": x, "y": step, "frac": 2.0 / 3.0, "it": 0}),
        ("step, it=1: one valid robust reweighting", False,
         {"x": x, "y": step, "frac": 2.0 / 3.0, "it": 1}),
        ("quadratic, it=2: residual scale remains nonzero", False,
         {"x": x, "y": quadratic, "frac": 2.0 / 3.0, "it": 2}),
    ]


def observed(p):
    from statsmodels.nonparametric.smoothers_lowess import lowess
    out = lowess(p["y"], p["x"], frac=p["frac"], it=p["it"],
                 return_sorted=False)
    return [float(v) for v in out]


def expected(p):
    # Cleveland lowess is a tricube-weighted local linear fit in a window of
    # floor(frac*n) points, followed by `it` bisquare robustness iterations.
    # For residuals r and s = 6*median(|r|), a point has robustness weight
    # (1-(r/s)**2)**2 when |r| < s, and zero otherwise.
    #
    # The reference implementation's documented stopping rule is:
    # "6 times the median absolute residual is less than 1e-7 times the mean
    # absolute residual".  On the step data this stops the iterations after
    # the first robust fit; that fit also agrees with R's stats::lowess.
    x, y, frac = p["x"], p["y"], p["frac"]
    n = len(x)
    k = max(2, min(n, int(math.floor(frac * n + 1e-12))))

    def fit(robustness):
        out = []
        for xi in x:
            h = sorted(abs(xj - xi) for xj in x)[k - 1]
            sw = swx = swxx = swy = swxy = 0.0
            for j in range(n):
                u = abs(x[j] - xi) / h
                if u >= 1.0:
                    continue
                w = robustness[j] * (1.0 - u ** 3) ** 3
                sw += w
                swx += w * x[j]
                swxx += w * x[j] * x[j]
                swy += w * y[j]
                swxy += w * x[j] * y[j]
            det = sw * swxx - swx * swx
            if det == 0.0:
                out.append(swy / sw)
            else:
                # Weighted local linear regression, evaluated at xi.
                intercept = swxx * swy - swx * swxy
                slope = sw * swxy - swx * swy
                out.append((intercept + slope * xi) / det)
        return out

    out = fit([1.0] * n)
    for _ in range(p["it"]):
        residuals = [y[j] - out[j] for j in range(n)]
        absolute = sorted(abs(r) for r in residuals)
        if n % 2:
            median = absolute[n // 2]
        else:
            median = (absolute[n // 2 - 1] + absolute[n // 2]) / 2.0
        scale = 6.0 * median
        mean_absolute = sum(absolute) / n
        if scale == 0.0 or scale < 1e-7 * mean_absolute:
            break
        robustness = []
        for r in residuals:
            if abs(r) < scale:
                robustness.append((1.0 - (r / scale) ** 2) ** 2)
            else:
                robustness.append(0.0)
        out = fit(robustness)
    return out
