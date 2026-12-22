"""scipy.ndimage.median adds the two central order statistics in the input dtype
when labels and index are both given, so bool groups truncate and int8 sums overflow."""


def cases():
    return [
        ("int8 even group, sum overflows", True, {"values": [65, 70], "dtype": "int8", "use_labels": True}),
        ("bool even group, both True", True, {"values": [1, 1], "dtype": "bool", "use_labels": True}),
        ("int8 odd group, middle doubled overflows", True, {"values": [65, 70, 75], "dtype": "int8", "use_labels": True}),
        ("int8 even group without labels", False, {"values": [65, 70], "dtype": "int8", "use_labels": False}),
        ("int16 even group, sum fits", False, {"values": [65, 70], "dtype": "int16", "use_labels": True}),
        ("int8 odd group without labels", False, {"values": [65, 70, 75], "dtype": "int8", "use_labels": False}),
        ("bool even group, one False", False, {"values": [1, 0], "dtype": "bool", "use_labels": True}),
    ]


def observed(p):
    import numpy as np
    import scipy.ndimage as ndi
    arr = np.asarray(p["values"], dtype=p["dtype"])
    if p["use_labels"]:
        labels = np.ones(arr.shape, dtype=int)
        return float(ndi.median(arr, labels=labels, index=[1])[0])
    return float(ndi.median(arr))


def expected(p):
    # The median of a sorted sample is the middle value for odd length and the
    # arithmetic mean of the two middle values for even length, computed in
    # exact arithmetic (no dtype overflow).
    vals = sorted(int(v) for v in p["values"])
    n = len(vals)
    if n % 2 == 1:
        return float(vals[n // 2])
    return (vals[n // 2 - 1] + vals[n // 2]) / 2.0
