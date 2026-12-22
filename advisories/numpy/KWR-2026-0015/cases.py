"""numpy ufunc.at drops updates when indices is an array containing negative ints."""


def cases():
    return [
        ("add.at, index array [-1]", True, {"op": "add", "x": [1.0], "idx": [-1], "v": 1.0}),
        ("add.at, index array [-1, 0]", True, {"op": "add", "x": [0.0, 0.0, 0.0], "idx": [-1, 0], "v": 2.0}),
        ("multiply.at, index array [-2]", True, {"op": "multiply", "x": [1.0, 3.0, 5.0], "idx": [-2], "v": 0.0}),
        ("subtract.at, index array [-1, -1]", True, {"op": "subtract", "x": [10.0, 20.0], "idx": [-1, -1], "v": 1.5}),
        ("add.at, scalar negative index", False, {"op": "add", "x": [1.0], "idx": -1, "v": 1.0}),
        ("add.at, non-negative index array", False, {"op": "add", "x": [0.0, 0.0, 0.0], "idx": [0, 2], "v": 2.0}),
        ("multiply.at, non-negative index array", False, {"op": "multiply", "x": [1.0, 3.0, 5.0], "idx": [1], "v": 0.0}),
    ]


def observed(p):
    import numpy as np
    x = np.array(p["x"], dtype=float)
    idx = p["idx"] if isinstance(p["idx"], int) else np.array(p["idx"])
    getattr(np, p["op"]).at(x, idx, p["v"])
    return x.tolist()


def expected(p):
    # numpy docs: "Performs unbuffered in place operation on operand 'a' for elements
    # specified by 'indices'."  Negative indices address elements from the end, exactly
    # as in a[indices] += v, and repeated indices accumulate one update per occurrence.
    x = list(p["x"])
    n = len(x)
    idx = [p["idx"]] if isinstance(p["idx"], int) else list(p["idx"])
    for i in idx:
        j = i + n if i < 0 else i
        if p["op"] == "add":
            x[j] = x[j] + p["v"]
        elif p["op"] == "subtract":
            x[j] = x[j] - p["v"]
        else:
            x[j] = x[j] * p["v"]
    return x
