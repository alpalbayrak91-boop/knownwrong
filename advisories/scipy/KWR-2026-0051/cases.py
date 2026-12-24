"""scipy.ndimage.median adds the two central order statistics in the input dtype
when labels and a sequence index are given, so bool groups yield True+True=True
and integer sums overflow or underflow (including odd-sized and 1-element groups)."""


def cases():
    return [
        ("int8 even group, sum overflows", True, {"values": [65, 70], "dtype": "int8", "index_mode": "list"}),
        ("int8 even group, negative underflow", True, {"values": [-70, -70], "dtype": "int8", "index_mode": "tuple"}),
        ("bool even group, both True", True, {"values": [1, 1], "dtype": "bool", "index_mode": "list"}),
        ("int8 single element, doubled overflows", True, {"values": [100], "dtype": "int8", "index_mode": "ndarray"}),
        ("bool single True", True, {"values": [1], "dtype": "bool", "index_mode": "range"}),
        ("uint8 even group, sum overflows", True, {"values": [130, 140], "dtype": "uint8", "index_mode": "list"}),
        ("int64 even group, sum overflows", True, {"values": [1 << 62, 1 << 62], "dtype": "int64", "index_mode": "list"}),
        ("int8 even group, scalar index", False, {"values": [65, 70], "dtype": "int8", "index_mode": "scalar"}),
        ("int8 even group, labels omitted with sequence index", False, {"values": [65, 70], "dtype": "int8", "index_mode": "labels_none"}),
        ("int8 even group without labels", False, {"values": [65, 70], "dtype": "int8", "index_mode": "none"}),
        ("int8 even group, sum fits exactly (127)", False, {"values": [63, 64], "dtype": "int8", "index_mode": "list"}),
        ("int8 even group, negative sum fits (-128)", False, {"values": [-64, -64], "dtype": "int8", "index_mode": "list"}),
        ("bool even group, one False", False, {"values": [1, 0], "dtype": "bool", "index_mode": "list"}),
    ]


def _groups(p):
    if "groups" in p:
        return p["groups"]
    return [p["values"]]


def observed(p):
    import numpy as np
    import scipy.ndimage as ndi

    groups = _groups(p)
    flat = [v for g in groups for v in g]
    arr = np.asarray(flat, dtype=p["dtype"])
    mode = p.get("index_mode", "list" if p.get("use_labels", True) else "none")
    if mode == "none":
        return [float(ndi.median(arr))]
    if mode == "labels_none":
        return [float(ndi.median(arr, labels=None, index=[1]))]
    labels_list = [idx for idx, g in enumerate(groups, 1) for _ in g]
    labels = np.asarray(labels_list, dtype=int)
    if mode == "scalar":
        return [float(ndi.median(arr, labels=labels, index=1))]
    ids = list(range(1, len(groups) + 1))
    if mode == "tuple":
        index = tuple(ids)
    elif mode == "ndarray":
        index = np.asarray(ids, dtype=int)
    elif mode == "range":
        index = range(1, len(groups) + 1)
    else:
        index = ids
    res = ndi.median(arr, labels=labels, index=index)
    return [float(v) for v in np.atleast_1d(res).tolist()]


def _median_one(vals, dtype):
    svals = sorted(int(v) for v in vals)
    n = len(svals)
    lo = svals[(n - 1) // 2]
    hi = svals[n // 2]
    if dtype in ("int64", "uint64"):
        return (float(lo) + float(hi)) / 2.0
    if n % 2 == 1:
        return float(hi)
    return (lo + hi) / 2.0


def expected(p):
    mode = p.get("index_mode", "list" if p.get("use_labels", True) else "none")
    groups = _groups(p)
    if mode in ("none", "labels_none"):
        flat = [v for g in groups for v in g]
        return [_median_one(flat, p["dtype"])]
    if mode == "scalar":
        return [_median_one(groups[0], p["dtype"])]
    return [_median_one(g, p["dtype"]) for g in groups]


def same(a, b):
    # Exact for <=53-bit integers and booleans; allows 1 ulp float64 rounding for 64-bit extremes.
    if len(a) != len(b):
        return False
    return all(x == y or abs(x - y) <= 1e-15 * max(1.0, abs(x), abs(y)) for x, y in zip(a, b))
