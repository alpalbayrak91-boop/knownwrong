"""xarray's bottleneck-backed rolling argmax/argmin mirror indices within each window."""


def cases():
    ramp = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    mixed = [5.0, 1.0, 4.0, 2.0, 8.0, 3.0, 7.0, 0.0]
    with_nan = [1.0, None, 5.0, 2.0, 9.0, 3.0]
    return [
        ("DataArray argmax, increasing ramp", True,
         {"api": "da", "values": ramp, "window": 3, "op": "argmax",
          "center": False, "min_periods": None, "use_bottleneck": True}),
        ("Dataset argmin, centered with min_periods=2", True,
         {"api": "ds", "values": mixed, "window": 4, "op": "argmin",
          "center": True, "min_periods": 2, "use_bottleneck": True}),
        ("2D DataArray argmax with NaN", True,
         {"api": "da_2d", "values": with_nan, "window": 3, "op": "argmax",
          "center": False, "min_periods": 2, "use_bottleneck": True}),
        ("DataArray argmax, window 1", False,
         {"api": "da", "values": mixed, "window": 1, "op": "argmax",
          "center": False, "min_periods": None, "use_bottleneck": True}),
        ("Dataset argmin, bottleneck disabled", False,
         {"api": "ds", "values": mixed, "window": 4, "op": "argmin",
          "center": True, "min_periods": 2, "use_bottleneck": False}),
        ("DataArray argmax, extreme at window midpoint", False,
         {"api": "da", "values": [2.0, 20.0, 5.0], "window": 3, "op": "argmax",
          "center": False, "min_periods": 3, "use_bottleneck": True}),
    ]


def observed(p):
    import numpy as np
    import xarray as xr

    arr = np.array([np.nan if v is None else float(v) for v in p["values"]], dtype=float)
    api = p.get("api", "da")
    w = p["window"]
    center = p.get("center", False)
    mp = p.get("min_periods", None)

    with xr.set_options(use_bottleneck=p["use_bottleneck"]):
        if api == "da_2d":
            da = xr.DataArray(np.vstack([arr, arr]), dims=("y", "time"))
            rolled = da.rolling(time=w, min_periods=mp, center=center)
            res = getattr(rolled, p["op"])().isel(y=0)
        elif api == "ds":
            da = xr.DataArray(arr, dims="time")
            rolled = xr.Dataset({"a": da}).rolling(time=w, min_periods=mp, center=center)
            res = getattr(rolled, p["op"])()["a"]
        else:
            da = xr.DataArray(arr, dims="time")
            rolled = da.rolling(time=w, min_periods=mp, center=center)
            res = getattr(rolled, p["op"])()
    # Incomplete or all-NaN windows produce NaN; encode them as -1 for exact comparison.
    return [(-1 if v != v else int(v)) for v in res.values.tolist()]


def expected(p):
    # Return all valid extreme offsets for each position (tie-breaking differs
    # between bottleneck and NumPy, so any tied extreme offset is accepted).
    vals = p["values"]
    n = len(vals)
    w = p["window"]
    center = p.get("center", False)
    mp = w if p.get("min_periods") is None else p["min_periods"]
    op = p["op"]

    out = []
    for i in range(n):
        start = i - (w // 2) if center else i - w + 1
        valid = []
        for j in range(w):
            idx = start + j
            if 0 <= idx < n and vals[idx] is not None:
                valid.append((vals[idx], j))
        if len(valid) < mp:
            out.append([-1])
            continue
        best = max(v for v, _ in valid) if op == "argmax" else min(v for v, _ in valid)
        out.append([j for v, j in valid if v == best])
    return out


def same(a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if isinstance(y, list):
            if x not in y:
                return False
        elif isinstance(x, list):
            if y not in x:
                return False
        elif x != y:
            return False
    return True
