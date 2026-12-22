"""numpy.array_split uses the row count as the axis-1 length for nested list input."""


def cases():
    return [
        ("2x3 list, axis=1, two sections", True,
         {"ary": [[1, 2, 3], [4, 5, 6]], "n": 2, "axis": 1}),
        ("2x4 list, axis=1, three sections", True,
         {"ary": [[1, 2, 3, 4], [5, 6, 7, 8]], "n": 3, "axis": 1}),
        ("3x5 list, axis=1, two sections", True,
         {"ary": [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10],
                  [11, 12, 13, 14, 15]], "n": 2, "axis": 1}),
        ("same 2x3 data converted to an ndarray", False,
         {"ary": [[1, 2, 3], [4, 5, 6]], "n": 2, "axis": 1,
          "as_array": True}),
        ("same 2x3 list but axis=0", False,
         {"ary": [[1, 2, 3], [4, 5, 6]], "n": 2, "axis": 0}),
        ("square list, so len(ary) equals the axis-1 length", False,
         {"ary": [[1, 2], [3, 4]], "n": 2, "axis": 1}),
    ]


def observed(p):
    import numpy as np
    ary = np.asarray(p["ary"]) if p.get("as_array") else p["ary"]
    parts = np.array_split(ary, p["n"], axis=p["axis"])
    return [part.tolist() for part in parts]


def expected(p):
    # Documented rule: for length l split into n integer sections, the first
    # l % n sections have size l//n + 1 and the rest have size l//n, along
    # `axis`. These inputs are rectangular nested lists, so axis 0 has length
    # len(ary) and axis 1 has length len(ary[0]).
    ary, n, axis = p["ary"], p["n"], p["axis"]
    length = len(ary) if axis == 0 else len(ary[0])
    sizes = [length // n + (1 if i < length % n else 0)
             for i in range(n)]

    pieces = []
    start = 0
    for size in sizes:
        stop = start + size
        if axis == 0:
            pieces.append([list(row) for row in ary[start:stop]])
        else:
            pieces.append([list(row[start:stop]) for row in ary])
        start = stop
    return pieces
