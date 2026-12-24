"""statsmodels lowess keeps reweighting after the robust residual scale collapses."""
import math


def cases():
    x = [float(i) for i in range(20)]
    step = [0.0] * 10 + [1.0] * 10
    quadratic = [1.0 + 0.05 * i + 0.01 * i * i for i in range(20)]
    const_out = [0.0] * 19 + [100.0]
    return [
        ("step, it=2", True, {"x": x, "y": step, "frac": 2.0 / 3.0, "it": 2}),
        ("step, it=3", True, {"x": x, "y": step, "frac": 2.0 / 3.0, "it": 3}),
        ("step, it=4", True, {"x": x, "y": step, "frac": 2.0 / 3.0, "it": 4}),
        ("step frac=0.4, it=1", True, {"x": x, "y": step, "frac": 0.4, "it": 1}),
        ("const+outlier, it=1", True, {"x": x, "y": const_out, "frac": 2.0 / 3.0, "it": 1}),
        ("step, it=0: initial fit only", False,
         {"x": x, "y": step, "frac": 2.0 / 3.0, "it": 0}),
        ("step, it=1: one valid robust reweighting", False,
         {"x": x, "y": step, "frac": 2.0 / 3.0, "it": 1}),
        ("quadratic, it=2: residual scale remains nonzero", False,
         {"x": x, "y": quadratic, "frac": 2.0 / 3.0, "it": 2}),
    ]


def observed(p):
    if p.get("api") == "sm":
        import statsmodels.api as sm
        fn = sm.nonparametric.lowess
    else:
        from statsmodels.nonparametric.smoothers_lowess import lowess as fn
    out = fn(
        p["y"],
        p["x"],
        frac=p["frac"],
        it=p["it"],
        return_sorted=p.get("return_sorted", False),
    )
    if p.get("return_sorted", False):
        return [float(row[1]) for row in out]
    return [float(v) for v in out]


def same(a, b):
    if len(a) != len(b):
        return False
    return all(math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-9) for x, y in zip(a, b))


def _lowess_reference(x, y, frac, it):
    n = len(x)
    k = max(2, min(n, int(math.floor(frac * n + 1e-12))))

    def fit(robustness):
        out = []
        for xi in x:
            h = sorted(abs(xj - xi) for xj in x)[k - 1]
            sw = swx = swxx = swy = swxy = 0.0
            for j in range(n):
                dx = x[j] - xi
                if h == 0.0:
                    w = robustness[j] if dx == 0.0 else 0.0
                else:
                    u = abs(dx) / h
                    if u >= 1.0:
                        continue
                    w = robustness[j] * (1.0 - u ** 3) ** 3
                sw += w
                swx += w * dx
                swxx += w * dx * dx
                swy += w * y[j]
                swxy += w * dx * y[j]
            if sw == 0.0:
                out.append(0.0)
                continue
            det = sw * swxx - swx * swx
            if det == 0.0:
                out.append(swy / sw)
            else:
                out.append((swxx * swy - swx * swxy) / det)
        return out

    out = fit([1.0] * n)
    for _ in range(it):
        residuals = [y[j] - out[j] for j in range(n)]
        absolute = sorted(abs(r) for r in residuals)
        if n % 2:
            median = absolute[n // 2]
        else:
            median = (absolute[n // 2 - 1] + absolute[n // 2]) / 2.0
        scale = 6.0 * median
        mean_absolute = sum(absolute) / n
        if mean_absolute == 0.0 or scale < 1e-7 * mean_absolute:
            break
        robustness = []
        for r in residuals:
            if abs(r) < scale:
                robustness.append((1.0 - (r / scale) ** 2) ** 2)
            else:
                robustness.append(0.0)
        out = fit(robustness)
    return out


def expected(p):
    out = _lowess_reference(p["x"], p["y"], p["frac"], p["it"])
    if p.get("return_sorted", False):
        pairs = sorted(zip(p["x"], out), key=lambda t: t[0])
        return [v for _, v in pairs]
    return out
