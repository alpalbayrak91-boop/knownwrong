"""numpy.loadtxt broadcasts values and drops columns for 1-D sub-arrays of nested structured dtypes."""


def _flatten(value):
    import numpy as np

    if isinstance(value, np.ndarray):
        out = []
        for elem in value.flat:
            out.extend(_flatten(elem))
        return out
    if isinstance(value, np.void):
        out = []
        for name in value.dtype.names:
            out.extend(_flatten(value[name]))
        return out
    return [float(value)]


def cases():
    return [
        ("nested struct sub-array, length 2", True,
         {"text": "100 1 2 3 4\n200 5 6 7 8\n", "delimiter": None, "ndmin": 0,
          "dtype": [("code", "int"), ("points", [("x", "float"), ("y", "float")], (2,))]}),
        ("nested struct sub-array, length 1", True,
         {"text": "100 1 2\n200 5 6\n", "delimiter": None, "ndmin": 0,
          "dtype": [("code", "int"), ("points", [("x", "float"), ("y", "float")], (1,))]}),
        ("nested struct sub-array, length 3, comma delimiter", True,
         {"text": "1,1,2,3,4,5,6\n2,7,8,9,10,11,12\n", "delimiter": ",", "ndmin": 0,
          "dtype": [("code", "int"), ("points", [("x", "float"), ("y", "float")], (3,))]}),
        ("1-field nested struct containing a 2-element sub-array", True,
         {"text": "100 1 2 3 4\n200 5 6 7 8\n", "delimiter": None, "ndmin": 0,
          "dtype": [("code", "int"), ("pts", [("v", "float", (2,))], (2,))]}),
        ("outer struct wrapping an inner 1-D struct sub-array", True,
         {"text": "100 1 2 3 4\n200 5 6 7 8\n", "delimiter": None, "ndmin": 0,
          "dtype": [("code", "int"), ("outer", [("points", [("x", "float"), ("y", "float")], (2,))])]}),
        ("single-row nested struct sub-array, ndmin=1", True,
         {"text": "100 1 2 3 4\n", "delimiter": None, "ndmin": 1,
          "dtype": [("code", "int"), ("points", [("x", "float"), ("y", "float")], (2,))]}),
        ("flat struct, no sub-array", False,
         {"text": "100 1 2 3 4\n200 5 6 7 8\n", "delimiter": None, "ndmin": 0,
          "dtype": [("code", "int"), ("x1", "float"), ("y1", "float"), ("x2", "float"), ("y2", "float")]}),
        ("plain float sub-array, length 4", False,
         {"text": "100 1 2 3 4\n200 5 6 7 8\n", "delimiter": None, "ndmin": 0,
          "dtype": [("code", "int"), ("vals", "float", (4,))]}),
        ("1-field nested struct sub-array (1 scalar leaf)", False,
         {"text": "100 1 2\n200 3 4\n", "delimiter": None, "ndmin": 0,
          "dtype": [("code", "int"), ("pts", [("x", "float")], (2,))]}),
        ("nested struct without sub-array", False,
         {"text": "100 1 2\n200 3 4\n", "delimiter": None, "ndmin": 0,
          "dtype": [("code", "int"), ("pt", [("x", "float"), ("y", "float")])]}),
    ]


def observed(p):
    import numpy as np

    arr = np.loadtxt(
        p["text"].splitlines(),
        dtype=np.dtype(p["dtype"]),
        delimiter=p["delimiter"],
        ndmin=p["ndmin"],
    )
    arr = np.atleast_1d(arr)
    return [_flatten(row) for row in arr.reshape(-1)]


def expected(p):
    delim = p["delimiter"]
    rows = []
    for line in p["text"].strip().splitlines():
        tokens = line.split(delim) if delim else line.split()
        rows.append([float(t) for t in tokens])
    return rows
