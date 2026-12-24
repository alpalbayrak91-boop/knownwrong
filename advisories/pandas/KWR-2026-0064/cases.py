"""DataFrame.reindex and reindex_like wrap -1 indexers into the last row/column
for homogeneous uint, float16, and complex frames when both axes change."""
import math


def cases():
    return [
        ("uint8, new row and column labels", True,
         {"op": "reindex", "data": [[1, 2], [3, 4]], "index": ["a", "b"], "columns": ["q", "w"],
          "new_index": ["a", "b", "c"], "new_columns": ["q", "w", "e"],
          "fill": 10, "dtype": "uint8"}),
        ("float16, reindex_like default NaN fill", True,
         {"op": "reindex_like", "data": [[1, 2], [3, 4]], "index": ["a", "b"], "columns": ["q", "w"],
          "new_index": ["a", "b", "c"], "new_columns": ["q", "w", "e"],
          "fill": None, "dtype": "float16"}),
        ("complex128, new row and reordered columns", True,
         {"op": "reindex", "data": [[1, 2], [3, 4]], "index": ["a", "b"], "columns": ["q", "w"],
          "new_index": ["a", "b", "c"], "new_columns": ["w", "q"],
          "fill": 0, "dtype": "complex128"}),
        ("int64, same expansion is correct", False,
         {"op": "reindex", "data": [[1, 2], [3, 4]], "index": ["a", "b"], "columns": ["q", "w"],
          "new_index": ["a", "b", "c"], "new_columns": ["q", "w", "e"],
          "fill": 10, "dtype": "int64"}),
        ("uint8, index axis only", False,
         {"op": "reindex", "data": [[1, 2], [3, 4]], "index": ["a", "b"], "columns": ["q", "w"],
          "new_index": ["a", "b", "c"], "new_columns": None,
          "fill": 10, "dtype": "uint8"}),
        ("uint8, columns unchanged", False,
         {"op": "reindex", "data": [[1, 2], [3, 4]], "index": ["a", "b"], "columns": ["q", "w"],
          "new_index": ["a", "b", "c"], "new_columns": ["q", "w"],
          "fill": 10, "dtype": "uint8"}),
        ("uint8, negative fill promotes to signed int", False,
         {"op": "reindex", "data": [[1, 2], [3, 4]], "index": ["a", "b"], "columns": ["q", "w"],
          "new_index": ["a", "b", "c"], "new_columns": ["q", "w", "e"],
          "fill": -1, "dtype": "uint8"}),
    ]


def _normalize(val, is_complex):
    if is_complex:
        v = complex(val)
        return [None if math.isnan(v.real) else float(v.real),
                None if math.isnan(v.imag) else float(v.imag)]
    if isinstance(val, bool):
        return bool(val)
    if isinstance(val, int):
        return float(val)
    v = float(val)
    return None if math.isnan(v) else v


def observed(p):
    import pandas as pd

    df = pd.DataFrame(p["data"], index=p["index"], columns=p["columns"], dtype=p["dtype"])
    if p["op"] == "reindex_like":
        other = pd.DataFrame(
            index=p["new_index"], columns=p["new_columns"], dtype=p["dtype"]
        )
        out = df.reindex_like(other)
    else:
        kwargs = {}
        if p["fill"] is not None:
            kwargs["fill_value"] = p["fill"]
        if p["new_index"] is not None:
            kwargs["index"] = p["new_index"]
        if p["new_columns"] is not None:
            kwargs["columns"] = p["new_columns"]
        out = df.reindex(**kwargs)
    is_c = p["dtype"].startswith("complex")
    return [[_normalize(v, is_c) for v in row] for row in out.values.tolist()]


def expected(p):
    rows = p["new_index"] if p["new_index"] is not None else p["index"]
    cols = p["new_columns"] if p["new_columns"] is not None else p["columns"]
    old = {}
    for i, r in enumerate(p["index"]):
        for j, c in enumerate(p["columns"]):
            old[(r, c)] = p["data"][i][j]
    is_c = p["dtype"].startswith("complex")
    fill = p["fill"]
    out = []
    for r in rows:
        row = []
        for c in cols:
            if (r, c) in old:
                row.append(_normalize(old[(r, c)], is_c))
            elif fill is None:
                row.append([None, 0.0] if is_c else None)
            else:
                row.append(_normalize(fill, is_c))
        out.append(row)
    return out
