"""rank() of nullable floats goes through an object array when a value is missing, and object arrays are compared with
an absolute tolerance of 1e-13."""


def cases():
    p_values = [3e-20, 0.04, None, 7e-16, 0.5]
    return [
        ("small p-values, one missing", True, {"dtype": "Float64", "method": "average", "ascending": True, "values": p_values}),
        ("the values of the report", True,
         {"dtype": "Float64", "method": "min", "ascending": True,
          "values": [5.4954145e29, -9.791984e-21, 9.3715776e-26, None, 1.8790257e-28]}),
        ("dense ranks of Float32", True, {"dtype": "Float32", "method": "dense", "ascending": True, "values": p_values}),
        ("method='first' with ascending=False", True, {"dtype": "Float64", "method": "first", "ascending": False, "values": p_values}),
        ("NumPy float64", False, {"dtype": "float64", "method": "average", "ascending": True, "values": p_values}),
        ("method='first' with ascending=True", False, {"dtype": "Float64", "method": "first", "ascending": True, "values": p_values}),
        ("1e-12 apart", False,
         {"dtype": "Float64", "method": "average", "ascending": True, "values": [1e-12, 0.04, None, 3e-12, 0.5]}),
    ]


def observed(p):
    import pandas as pd

    asc = p.get("ascending", True)
    r = pd.Series(p["values"], dtype=p["dtype"]).rank(method=p["method"], ascending=asc)
    return [None if missing else float(v) for v, missing in zip(r.tolist(), r.isna().tolist())]


def expected(p):
    asc = p.get("ascending", True)
    non_null = [v for v in p["values"] if v is not None]
    ordered = sorted(non_null, reverse=(not asc))
    distinct = []
    for v in ordered:
        if not distinct or distinct[-1] != v:
            distinct.append(v)
    seen, out = {}, []
    for v in p["values"]:
        if v is None:
            out.append(None)
            continue
        low, n = ordered.index(v) + 1, ordered.count(v)
        seen[v] = seen.get(v, 0) + 1
        out.append(float({
            "average": low + (n - 1) / 2,
            "min": low,
            "max": low + n - 1,
            "dense": distinct.index(v) + 1,
            "first": low + seen[v] - 1,
        }[p["method"]]))
    return out
