"""signal.resample returns wrong resampled positions for signed/narrow-unsigned integer,
datetime64, and timedelta64 t when the 64-bit intermediate product overflows (or hits NaT at -2**63)."""

E18 = 10 ** 18


def cases():
    return [
        ("int64, resample to the same number of samples", True,
         {"dtype": "int64", "t0": 0, "dt": E18, "n": 4, "num": 4}),
        ("int64, nonzero start and downsampling", True,
         {"dtype": "int64", "t0": E18, "dt": 2 * E18, "n": 4, "num": 3}),
        ("daily datetime64[ns] for a year, 2-D along axis=-1, num=294", True,
         {"dtype": "datetime64[ns]", "t0": 1672531200 * 10 ** 9, "dt": 86400 * 10 ** 9,
          "n": 365, "num": 294, "ndim": 2}),
        ("timedelta64[ns] overflow", True,
         {"dtype": "timedelta64[ns]", "t0": 0, "dt": E18, "n": 4, "num": 4}),
        ("timedelta64[ns] exact -2**63 product becomes NaT", True,
         {"dtype": "timedelta64[ns]", "t0": 0, "dt": -(1 << 61), "n": 2, "num": 3}),
        ("uint64 with the same large span promotes to float64", False,
         {"dtype": "uint64", "t0": 0, "dt": E18, "n": 4, "num": 4}),
        ("int64 exact -2**63 product fits in two's complement", False,
         {"dtype": "int64", "t0": 0, "dt": -(1 << 61), "n": 2, "num": 3}),
        ("float64 with the same large span", False,
         {"dtype": "float64", "t0": 0, "dt": E18, "n": 4, "num": 4}),
        ("daily datetime64[ns] for a year, num=293 just below limit", False,
         {"dtype": "datetime64[ns]", "t0": 1672531200 * 10 ** 9, "dt": 86400 * 10 ** 9, "n": 365, "num": 293}),
        ("int64 with a small, non-overflowing span", False,
         {"dtype": "int64", "t0": 0, "dt": 10, "n": 5, "num": 7}),
    ]


def _is_time_dtype(dt_name):
    return dt_name.startswith("datetime64") or dt_name.startswith("timedelta64")


def observed(p):
    import numpy as np
    from scipy.signal import resample

    vals_list = [p["t0"] + i * p["dt"] for i in range(p["n"])]
    if p["dtype"] in ("float64", "float32"):
        t = np.array(vals_list, dtype=getattr(np, p["dtype"]))
    elif p["dtype"] == "uint64":
        t = np.array(vals_list, dtype=np.uint64)
    else:
        t = np.array(vals_list, dtype=np.int64)
        if p["dtype"] != "int64":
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
    values = t_new.astype("int64") if t_new.dtype.kind in ("M", "m") else t_new
    # datetime64/timedelta64 values are whole units: scaling dt by n/num truncates up to 1 unit per step.
    tolerance = p["num"] + 1.0 if _is_time_dtype(p["dtype"]) else 0.0
    return [[float(v) for v in values.tolist()], tolerance]


def expected(p):
    t0, dt, n, num = p["t0"], p["dt"], p["n"], p["num"]
    grid = [(t0 * num + k * dt * n) / num for k in range(num)]
    tolerance = p["num"] + 1.0 if _is_time_dtype(p["dtype"]) else 0.0
    return [grid, tolerance]


def same(a, b):
    import math
    (got, _), (want, unit) = a, b
    scale = 1e-9 * max([abs(v) for v in want] or [0.0])
    return len(got) == len(want) and all(math.isclose(x, y, rel_tol=1e-9, abs_tol=unit + scale) for x, y in zip(got, want))
