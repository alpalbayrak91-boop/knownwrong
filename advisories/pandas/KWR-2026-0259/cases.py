"""pandas.DataFrame.melt overwrites id_vars data when var_name collides with an id_var name."""


def cases():
    return [
        ("var_name equals id_var 'id'", True,
         {"data": {"id": [1, 2], "a": [10, 20], "b": [100, 200]},
          "id_vars": ["id"], "var_name": "id"}),
        ("var_name equals id_var 'key'", True,
         {"data": {"key": ["x", "y"], "a": [1, 2], "b": [3, 4]},
          "id_vars": ["key"], "var_name": "key"}),
        ("var_name equals second id_var", True,
         {"data": {"g": [1, 1], "id": [5, 6], "a": [7, 8]},
          "id_vars": ["g", "id"], "var_name": "id"}),
        ("same input with noncolliding var_name", False,
         {"data": {"id": [1, 2], "a": [10, 20], "b": [100, 200]},
          "id_vars": ["id"], "var_name": "variable"}),
        ("var_name equals a consumed value column, not an id_var", False,
         {"data": {"id": [1, 2], "a": [10, 20], "b": [100, 200]},
          "id_vars": ["id"], "var_name": "a"}),
        ("multiple id_vars with noncolliding var_name", False,
         {"data": {"g": [1, 1], "id": [5, 6], "a": [7, 8]},
          "id_vars": ["g", "id"], "var_name": "variable"}),
    ]


def observed(p):
    import pandas as pd
    df = pd.DataFrame(p["data"])
    out = df.melt(id_vars=p["id_vars"], var_name=p["var_name"])
    # Positional access avoids selecting both columns when labels are duplicated.
    return [[str(v) for v in out.iloc[:, i].tolist()]
            for i in range(len(p["id_vars"]))]


def expected(p):
    # The docs define id_vars as "Column(s) to use as identifier variables" and
    # say value_vars defaults to "all columns that are not set as id_vars".
    # Those value columns are stacked one after another, so each identifier
    # column is repeated wholesale once per value column, without changing values.
    data = p["data"]
    n_rows = len(next(iter(data.values())))
    n_value_cols = len(data) - len(p["id_vars"])
    result = []
    for name in p["id_vars"]:
        col = data[name]
        result.append([str(col[i])
                       for _ in range(n_value_cols)
                       for i in range(n_rows)])
    return result
