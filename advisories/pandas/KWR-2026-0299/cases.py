"""rank() of nullable floats goes through an object array when a value is missing, and object arrays are compared with
an absolute tolerance of 1e-13."""


def cases():
    p_values = [3e-20, 0.04, None, 7e-16, 0.5]
    return [
        ("small p-values, one missing", True, {"dtype": "Float64", "method": "average", "values": p_values}),
        ("the values of the report", True,
         {"dtype": "Float64", "method": "min",
          "values": [5.4954145e29, -9.791984e-21, 9.3715776e-26, None, 1.8790257e-28]}),
        ("dense ranks of Float32", True, {"dtype": "Float32", "method": "dense", "values": p_values}),
        ("nothing missing", False,
         {"dtype": "Float64", "method": "average", "values": [3e-20, 0.04, 7e-16, 0.5]}),
        ("NumPy float64", False, {"dtype": "float64", "method": "average", "values": p_values}),
        ("method='first'", False, {"dtype": "Float64", "method": "first", "values": p_values}),
        ("1e-12 apart", False,
         {"dtype": "Float64", "method": "average", "values": [1e-12, 0.04, None, 3e-12, 0.5]}),
    ]


def observed(p):
    import pandas as pd

    r = pd.Series(p["values"], dtype=p["dtype"]).rank(method=p["method"])
    return [None if missing else float(v) for v, missing in zip(r.tolist(), r.isna().tolist())]


def expected(p):
    # Definition of a rank: position in sorted order; equal values share the average, lowest or highest position, or count
    # as one ("dense"); missing values have no rank.
    known = sorted(v for v in p["values"] if v is not None)
    distinct = sorted(set(known))
    seen, out = {}, []
    for v in p["values"]:
        if v is None:
            out.append(None)
            continue
        low, n = known.index(v) + 1, known.count(v)
        seen[v] = seen.get(v, 0) + 1
        out.append(float({"average": low + (n - 1) / 2, "min": low, "max": low + n - 1, "dense": distinct.index(v) + 1,
                          "first": low + seen[v] - 1}[p["method"]]))
    return out
