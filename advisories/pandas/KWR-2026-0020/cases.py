"""DataFrame.replace drops the precomputed mask when splitting a multi-column block
for a dtype-upcasting replacement, re-replacing values produced by an earlier step."""
import math


def cases():
    return [
        ("int64 dict chain to NaN", True,
         {"data": [[0, 1], [1, 0], [2, 2]], "dtype": "int64", "form": "dict",
          "pairs": [[0, 1], [1, None]]}),
        ("int64 list form chain to float", True,
         {"data": [[3, 4], [4, 3]], "dtype": "int64", "form": "list",
          "pairs": [[3, 4], [4, 1.5]]}),
        ("float64 dict chain to str", True,
         {"data": [[0.0, 1.0], [1.0, 0.0]], "dtype": "float64", "form": "dict",
          "pairs": [[0.0, 1.0], [1.0, "x"]]}),
        ("bool dict chain to NaN", True,
         {"data": [[False, True], [True, False]], "dtype": "bool", "form": "dict",
          "pairs": [[False, True], [True, None]]}),
        ("int64 no upcast (int target)", False,
         {"data": [[0, 1], [1, 0], [2, 2]], "dtype": "int64", "form": "dict",
          "pairs": [[0, 1], [1, 10]]}),
        ("single column DataFrame", False,
         {"data": [[0], [1], [2]], "dtype": "int64", "form": "dict",
          "pairs": [[0, 1], [1, None]]}),
        ("reversed order (upcast first)", False,
         {"data": [[0, 1], [1, 0], [2, 2]], "dtype": "int64", "form": "dict",
          "pairs": [[1, None], [0, 1]]}),
    ]


def _norm(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return bool(v)
    if isinstance(v, int):
        return float(v)
    if isinstance(v, float):
        return None if math.isnan(v) else float(v)
    return str(v)


def observed(p):
    import numpy as np
    import pandas as pd

    df = pd.DataFrame(p["data"], dtype=p["dtype"])
    pairs = [(k, np.nan if v is None else v) for k, v in p["pairs"]]
    if p["form"] == "dict":
        out = df.replace(dict(pairs))
    else:
        out = df.replace([k for k, _ in pairs], [v for _, v in pairs])
    return [[_norm(v) for v in row] for row in out.values.tolist()]


def expected(p):
    mapping = {k: v for k, v in p["pairs"]}
    return [[_norm(mapping.get(v, v)) for v in row] for row in p["data"]]
