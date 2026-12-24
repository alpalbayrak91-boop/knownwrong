"""Multi-column list.set_* operations collapse selected columns into one expression."""


def cases():
    column_data = {
        "a": [[1, 2, 3], [1, 1, 1], [4]],
        "b": [[4, 2, 1], [2, 1, 12], [4]],
        "c": [[1, 2], [2, 1, 76], [8, 9]],
    }
    original_data = {
        "a": [[1, 2], [1, 2]],
        "b": [[1, 3], [2, 3]],
        "c": [[1, 2], [1, 2]],
    }
    literal_data = {
        "a": [[1, 2, 3], [4]],
        "b": [[2, 3, 4], [4]],
    }
    str_data = {
        "a": [["x", "y"], ["z"]],
        "b": [["y", "z"], ["z"]],
        "c": [["x", "z"], ["w"]],
    }
    return [
        ("two columns, set_intersection, select", True, dict(
            column_data, method="set_intersection", cols=["a", "b"], other="c", mode="select", dtype="int")),
        ("two columns, set_intersection, with_columns", True, dict(
            original_data, method="set_intersection", cols=["a", "b"], other="c", mode="with_columns", dtype="int")),
        ("two columns, set_intersection, literal other", True, dict(
            literal_data, method="set_intersection", cols=["a", "b"], other=[2, 4], mode="select", dtype="int")),
        ("two columns, set_union, select", True, dict(
            column_data, method="set_union", cols=["a", "b"], other="c", mode="select", dtype="int")),
        ("two columns, set_difference, with_columns", True, dict(
            column_data, method="set_difference", cols=["a", "b"], other="c", mode="with_columns", dtype="int")),
        ("two columns, set_symmetric_difference, str", True, dict(
            str_data, method="set_symmetric_difference", cols=["a", "b"], other="c", mode="select", dtype="str")),
        ("one column, set_intersection, select", False, dict(
            column_data, method="set_intersection", cols=["a"], other="c", mode="select", dtype="int")),
        ("one column, set_union, with_columns", False, dict(
            original_data, method="set_union", cols=["b"], other="c", mode="with_columns", dtype="int")),
        ("one column, set_difference, literal other", False, dict(
            literal_data, method="set_difference", cols=["a"], other=[2, 4], mode="select", dtype="int")),
    ]


def observed(p):
    import polars as pl
    data = {k: v for k, v in p.items() if k not in ("cols", "other", "mode", "method", "dtype")}
    inner = pl.String if p.get("dtype") == "str" else pl.Int64
    schema = {k: pl.List(inner) for k in data}
    df = pl.DataFrame(data, schema=schema)
    expr = getattr(pl.col(*p["cols"]).list, p["method"])(p["other"])
    out = df.select(expr) if p["mode"] == "select" else df.with_columns(expr)
    # Include every requested output column that exists; a missing key is evidence.
    return {name: out[name].to_list() for name in out.columns if name in p["cols"]}


def expected(p):
    data = {k: v for k, v in p.items() if k not in ("cols", "other", "mode", "method", "dtype")}
    method = p["method"]
    out = {}
    for name in p["cols"]:
        rows = []
        for i, values in enumerate(data[name]):
            other = data[p["other"]][i] if isinstance(p["other"], str) else p["other"]
            if values is None or other is None:
                rows.append(None)
                continue
            a, b = set(values), set(other)
            if method == "set_intersection":
                r = a & b
            elif method == "set_union":
                r = a | b
            elif method == "set_difference":
                r = a - b
            else:
                r = a ^ b
            rows.append(sorted(r, key=lambda x: (x is None, x)))
        out[name] = rows
    return out


def same(a, b):
    # Set operation element order is not part of the contract.
    if set(a) != set(b):
        return False
    for name in a:
        if len(a[name]) != len(b[name]):
            return False
        for ar, er in zip(a[name], b[name]):
            if (ar is None) != (er is None):
                return False
            if ar is not None and sorted(ar, key=lambda x: (x is None, x)) != sorted(er, key=lambda x: (x is None, x)):
                return False
    return True
