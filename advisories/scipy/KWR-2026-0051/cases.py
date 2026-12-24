"""scipy.ndimage.median adds the two central order statistics in the input dtype
when labels and a sequence index are given, so bool groups yield True+True=True
and integer sums overflow (including odd-sized and 1-element groups)."""


def cases():
    return [
        ("int8 even group, sum overflows", True, {"values": [65, 70], "dtype": "int8", "index_mode": "list"}),
        ("bool even group, both True", True, {"values": [1, 1], "dtype": "bool", "index_mode": "list"}),
        ("int8 single element, doubled overflows", True, {"values": [100], "dtype": "int8", "index_mode": "list"}),
        ("bool single True", True, {"values": [1], "dtype": "bool", "index_mode": "list"}),
        ("uint8 even group, sum overflows", True, {"values": [130, 140], "dtype": "uint8", "index_mode": "list"}),
        ("int8 even group, scalar index", False, {"values": [65, 70], "dtype": "int8", "index_mode": "scalar"}),
        ("int8 even group without labels", False, {"values": [65, 70], "dtype": "int8", "index_mode": "none"}),
        ("int8 even group, sum fits exactly (127)", False, {"values": [63, 64], "dtype": "int8", "index_mode": "list"}),
        ("int8 even group, negative sum fits (-128)", False, {"values": [-64, -64], "dtype": "int8", "index_mode": "list"}),
        ("bool even group, one False", False, {"values": [1, 0], "dtype": "bool", "index_mode": "list"}),
    ]


def observed(p):
    import numpy as np
    import scipy.ndimage as ndi

    arr = np.asarray(p["values"], dtype=p["dtype"])
    mode = p.get("index_mode", "list" if p.get("use_labels", True) else "none")
    if mode == "none":
        return float(ndi.median(arr))
    labels = np.ones(arr.shape, dtype=int)
    if mode == "scalar":
        return float(ndi.median(arr, labels=labels, index=1))
    return float(ndi.median(arr, labels=labels, index=[1])[0])


def expected(p):
    vals = sorted(int(v) for v in p["values"])
    n = len(vals)
    if n % 2 == 1:
        return float(vals[n // 2])
    return (vals[n // 2 - 1] + vals[n // 2]) / 2.0
