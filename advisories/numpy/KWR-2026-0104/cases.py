"""numpy.loadtxt broadcasts values and drops columns for nested structured sub-arrays."""


def cases():
    return [
        ("nested struct sub-array, length 2", True,
         {"text": "100 1 2 3 4\n200 5 6 7 8\n",
          "dtype": [("code", "int"),
                    ("points", [("x", "float"), ("y", "float")], (2,))]}),
        ("nested struct sub-array, three rows", True,
         {"text": "1 10 20 30 40\n2 50 60 70 80\n3 90 100 110 120\n",
          "dtype": [("code", "int"),
                    ("points", [("x", "float"), ("y", "float")], (2,))]}),
        ("nested struct sub-array, length 3", True,
         {"text": "1 1 2 3 4 5 6\n2 7 8 9 10 11 12\n",
          "dtype": [("code", "int"),
                    ("points", [("x", "float"), ("y", "float")], (3,))]}),
        ("nested struct sub-array, length 1", True,
         {"text": "100 1 2\n200 5 6\n",
          "dtype": [("code", "int"),
                    ("points", [("x", "float"), ("y", "float")], (1,))]}),
        ("flat struct, no sub-array", False,
         {"text": "100 1 2 3 4\n200 5 6 7 8\n",
          "dtype": [("code", "int"), ("x1", "float"), ("y1", "float"),
                    ("x2", "float"), ("y2", "float")]}),
        ("plain float sub-array, length 4", False,
         {"text": "100 1 2 3 4\n200 5 6 7 8\n",
          "dtype": [("code", "int"), ("vals", "float", (4,))]}),
        ("plain float sub-array, length 2", False,
         {"text": "1 -1.5 2.5\n2 3.5 -4.5\n3 5.5 6.5\n",
          "dtype": [("code", "int"), ("vals", "float", (2,))]}),
    ]


def observed(p):
    import numpy as np
    arr = np.loadtxt(p["text"].splitlines(), dtype=np.dtype(p["dtype"]))
    # Flatten each structured row to its scalar leaves in dtype order.
    out = []
    for row in arr:
        flat = []
        for name in arr.dtype.names:
            value = row[name]
            if isinstance(value, np.ndarray) and value.dtype.names:
                for element in value:
                    flat.extend(float(element[n]) for n in value.dtype.names)
            elif isinstance(value, np.ndarray):
                flat.extend(float(x) for x in value)
            else:
                flat.append(float(value))
        out.append(flat)
    return out


def expected(p):
    # Documented rule: "Each row in the input file is converted to a row in
    # the output array." Fields and sub-array elements consume successive
    # whitespace-separated values, so these scalar leaves must be exactly
    # the input tokens in their original left-to-right order.
    return [[float(token) for token in line.split()]
            for line in p["text"].strip().splitlines()]
