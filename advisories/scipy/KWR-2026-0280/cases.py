"""signal.resample returns wrong resampled times for integer and datetime64 t when the integer product overflows.

Affected releases compute np.arange(num) * (t[1] - t[0]) * len(x) / num in 64-bit integers. When the product passes
2**63 the largest values wrap around and the returned time grid jumps backwards. The correct grid is
t[0] + k * (t[1] - t[0]) * len(x) / num for k = 0 .. num - 1.
"""
from fractions import Fraction

E18 = 10 ** 18


def cases():
    return [
        ("int64, resample to the same number of samples", True,
         {"dtype": "int64", "t0": 0, "dt": E18, "n": 4, "num": 4}),
        ("int64, nonzero start and downsampling", True,
         {"dtype": "int64", "t0": E18, "dt": 2 * E18, "n": 4, "num": 3}),
        ("int64, five samples upsampled to seven", True,
         {"dtype": "int64", "t0": 0, "dt": E18 // 2, "n": 5, "num": 7}),
        ("daily datetime64[ns] for a year, same length", True,
         {"dtype": "datetime64[ns]", "t0": 1672531200 * 10 ** 9, "dt": 86400 * 10 ** 9, "n": 365, "num": 365}),
        ("daily datetime64[ns] for a year, upsampled", True,
         {"dtype": "datetime64[ns]", "t0": 1672531200 * 10 ** 9, "dt": 86400 * 10 ** 9, "n": 365, "num": 700}),
        ("float64 with the same large span", False,
         {"dtype": "float64", "t0": 0, "dt": E18, "n": 4, "num": 4}),
        ("float64 with the same nonzero start", False,
         {"dtype": "float64", "t0": E18, "dt": 2 * E18, "n": 4, "num": 3}),
        ("int64 with a small, non-overflowing span", False,
         {"dtype": "int64", "t0": 0, "dt": 10, "n": 5, "num": 7}),
        ("one second datetime64[ns] for a day, same length", False,
         {"dtype": "datetime64[ns]", "t0": 1672531200 * 10 ** 9, "dt": 10 ** 9, "n": 86400, "num": 86400}),
        ("daily datetime64[ns] for a month", False,
         {"dtype": "datetime64[ns]", "t0": 1672531200 * 10 ** 9, "dt": 86400 * 10 ** 9, "n": 31, "num": 31}),
    ]


def observed(p):
    import numpy as np
    from scipy.signal import resample

    t = np.array([p["t0"] + i * p["dt"] for i in range(p["n"])], dtype=np.int64 if p["dtype"] != "float64" else np.float64)
    if p["dtype"].startswith("datetime64"):
        t = t.astype(p["dtype"])
    elif p["dtype"] not in ("int64", "float64"):
        t = t.astype(p["dtype"])
    x = np.arange(p["n"], dtype=float)
    if p.get("ndim") == 2:
        x = np.stack([x, x[::-1]], axis=0)
    kw = {}
    if p.get("window"):
        kw["window"] = p["window"]
    if p.get("domain") == "freq":
        kw["domain"] = "freq"
        x = x + 0j
    _, t_new = resample(x, p["num"], t=t, axis=-1 if p.get("ndim") == 2 else 0, **kw)
    values = t_new.astype("int64") if t_new.dtype.kind == "M" else t_new
    # datetime64 values are whole units: the grid may be off by one unit per step, nothing more
    tolerance = p["num"] + 1.0 if p["dtype"].startswith("datetime64") else 0.0
    return [[float(v) for v in values.tolist()], tolerance]


def expected(p):
    # The documentation: t holds the equally spaced sample positions of x; the result keeps the duration N*dt and uses
    # the spacing N*dt/num. Python integers and fractions leave no room for overflow or rounding.
    grid = [float(p["t0"] + Fraction(k * p["dt"] * p["n"], p["num"])) for k in range(p["num"])]
    tolerance = p["num"] + 1.0 if p["dtype"].startswith("datetime64") else 0.0
    return [grid, tolerance]


def same(a, b):
    import math
    # float64 cannot hold the grid to better than 1e-9 of its largest value (a point near zero may be a difference of
    # two numbers of size 1e17); datetime64 grids are also allowed one unit of rounding per point.
    (got, _), (want, unit) = a, b
    scale = 1e-9 * max(abs(v) for v in want)
    return len(got) == len(want) and all(math.isclose(x, y, rel_tol=1e-9, abs_tol=unit + scale) for x, y in zip(got, want))
