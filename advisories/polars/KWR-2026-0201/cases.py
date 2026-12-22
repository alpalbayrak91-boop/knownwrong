"""Multi-column list.set_intersection operates on the wrong polars columns."""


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
    return [
        ("two columns, column other, select", True, dict(
            column_data, cols=["a", "b"], other="c", mode="select")),
        ("two columns, column other, with_columns", True, dict(
            original_data, cols=["a", "b"], other="c", mode="with_columns")),
        ("two columns, literal other", True, dict(
            literal_data, cols=["a", "b"], other=[2, 4], mode="select")),
        ("one column, column other, select", False, dict(
            column_data, cols=["a"], other="c", mode="select")),
        ("one column, column other, with_columns", False, dict(
            original_data, cols=["b"], other="c", mode="with_columns")),
        ("one column, literal other", False, dict(
            literal_data, cols=["a"], other=[2, 4], mode="select")),
    ]


def observed(p):
    import polars as pl
    data = {k: v for k, v in p.items() if k not in ("cols", "other", "mode")}
    df = pl.DataFrame(data)
    expr = pl.col(*p["cols"]).list.set_intersection(p["other"])
    if p["mode"] == "select":
        out = df.select(expr)
    else:
        out = df.with_columns(expr)
    # Include every requested output that exists; a missing key is itself evidence.
    return {name: out[name].to_list() for name in out.columns if name in p["cols"]}


def expected(p):
    # Documentation: "Compute the SET intersection between the elements in this
    # list and the elements of `other`." A multi-column expression is evaluated
    # independently for each selected column, preserving that column's name.
    data = {k: v for k, v in p.items() if k not in ("cols", "other", "mode")}
    out = {}
    for name in p["cols"]:
        rows = []
        for i, values in enumerate(data[name]):
            if isinstance(p["other"], str):
                other = data[p["other"]][i]
            else:
                other = p["other"]
            # SET intersection removes duplicates; sorting gives a canonical value.
            rows.append(sorted(set(values).intersection(other)))
        out[name] = rows
    return out


def same(a, b):
    # The order of values in a set intersection is not part of the contract.
    if set(a) != set(b):
        return False
    for name in a:
        if len(a[name]) != len(b[name]):
            return False
        for actual_row, expected_row in zip(a[name], b[name]):
            if sorted(actual_row) != sorted(expected_row):
                return False
    return True
