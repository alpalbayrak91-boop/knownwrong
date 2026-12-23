"""xarray's bottleneck-backed rolling argmax/argmin mirror indices within each window."""


def cases():
    ramp = list(range(10))
    mixed = [5, 1, 4, 2, 8, 3, 7, 0, 6, 9]
    return [
        ("argmax, increasing ramp", True,
         {"values": ramp, "window": 3, "op": "argmax", "use_bottleneck": True}),
        ("argmin, increasing ramp", True,
         {"values": ramp, "window": 3, "op": "argmin", "use_bottleneck": True}),
        ("argmax, mixed series", True,
         {"values": mixed, "window": 4, "op": "argmax", "use_bottleneck": True}),
        ("argmin, mixed series", True,
         {"values": mixed, "window": 4, "op": "argmin", "use_bottleneck": True}),
        ("argmax, window 1", False,
         {"values": mixed, "window": 1, "op": "argmax", "use_bottleneck": True}),
        ("argmin, window 1", False,
         {"values": mixed, "window": 1, "op": "argmin", "use_bottleneck": True}),
        ("argmax, bottleneck disabled", False,
         {"values": mixed, "window": 4, "op": "argmax", "use_bottleneck": False}),
        ("argmin, bottleneck disabled", False,
         {"values": mixed, "window": 4, "op": "argmin", "use_bottleneck": False}),
    ]


def observed(p):
    import xarray as xr

    da = xr.DataArray(
        p["values"], dims="time", coords={"time": list(range(len(p["values"])))}
    )
    with xr.set_options(use_bottleneck=p["use_bottleneck"]):
        rolled = da.rolling(time=p["window"], center=False)
        result = getattr(rolled, p["op"])()
    # Incomplete leading windows are NaN; encode them as -1 for exact comparison.
    return [(-1 if v != v else int(v)) for v in result.values.tolist()]


def expected(p):
    # The trailing window ending at i is values[i-w+1:i+1]. Its extreme's index
    # is counted from the start of that window. As in NumPy's argmax/argmin,
    # "the indices corresponding to the first occurrence are returned" for ties.
    # The first w-1 windows do not meet the default min_periods=w and are NaN.
    vals, w, op = p["values"], p["window"], p["op"]
    out = []
    for i in range(len(vals)):
        if i < w - 1:
            out.append(-1)
            continue
        window = vals[i - w + 1:i + 1]
        target = max(window) if op == "argmax" else min(window)
        out.append(window.index(target))
    return out


def same(a, b):
    # Compare the full series, treating the NaN-encoded -1 entries as equal.
    return list(a) == list(b)
