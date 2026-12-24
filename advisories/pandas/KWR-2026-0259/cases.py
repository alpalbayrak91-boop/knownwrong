"""pandas.DataFrame.melt and pandas.melt overwrite columns when output names collide via var_name."""


def cases():
    return [
        ("df.melt var_name equals id_var 'id'", True,
         {"func": "df.melt", "columns": ["id", "a", "b"], "rows": [[1, 10, 100], [2, 20, 200]],
          "id_vars": ["id"], "value_vars": None, "var_name": "id", "value_name": "value",
          "ignore_index": True, "multiindex": False}),
        ("pd.melt var_name equals value_name", True,
         {"func": "pd.melt", "columns": ["id", "a", "b"], "rows": [[1, 10, 100], [2, 20, 200]],
          "id_vars": ["id"], "value_vars": None, "var_name": "x", "value_name": "x",
          "ignore_index": True, "multiindex": False}),
        ("df.melt default var_name collides with id_var 'variable'", True,
         {"func": "df.melt", "columns": ["id", "variable", "a"], "rows": [[1, 9, 10], [2, 8, 20]],
          "id_vars": ["id", "variable"], "value_vars": ["a"], "var_name": None, "value_name": "value",
          "ignore_index": True, "multiindex": False}),
        ("df.melt MultiIndex duplicate var_name", True,
         {"func": "df.melt", "columns": [["id", ""], ["g1", "a"], ["g2", "b"]],
          "rows": [[1, 10, 100], [2, 20, 200]],
          "id_vars": [["id", ""]], "value_vars": [["g1", "a"], ["g2", "b"]],
          "var_name": ["x", "x"], "value_name": "value", "ignore_index": True, "multiindex": True}),
        ("df.melt noncolliding var_name", False,
         {"func": "df.melt", "columns": ["id", "a", "b"], "rows": [[1, 10, 100], [2, 20, 200]],
          "id_vars": ["id"], "value_vars": None, "var_name": "variable", "value_name": "value",
          "ignore_index": True, "multiindex": False}),
        ("df.melt var_name equals consumed value_var", False,
         {"func": "df.melt", "columns": ["id", "a", "b"], "rows": [[1, 10, 100], [2, 20, 200]],
          "id_vars": ["id"], "value_vars": None, "var_name": "a", "value_name": "value",
          "ignore_index": True, "multiindex": False}),
        ("pd.melt var_name equals unused column", False,
         {"func": "pd.melt", "columns": ["id", "a", "b"], "rows": [[1, 10, 100], [2, 20, 200]],
          "id_vars": ["id"], "value_vars": ["a"], "var_name": "b", "value_name": "value",
          "ignore_index": True, "multiindex": False}),
        ("df.melt MultiIndex distinct var_name", False,
         {"func": "df.melt", "columns": [["id", ""], ["g1", "a"], ["g2", "b"]],
          "rows": [[1, 10, 100], [2, 20, 200]],
          "id_vars": [["id", ""]], "value_vars": [["g1", "a"], ["g2", "b"]],
          "var_name": ["v0", "v1"], "value_name": "value", "ignore_index": True, "multiindex": True}),
    ]


def _resolved_var_names(p):
    if p["var_name"] is not None:
        return list(p["var_name"]) if isinstance(p["var_name"], list) else [p["var_name"]]
    if p["multiindex"]:
        return ["variable_{}".format(i) for i in range(len(p["columns"][0]))]
    return ["variable"]


def _build_df(p, pd):
    if p["multiindex"]:
        cols = pd.MultiIndex.from_tuples([tuple(c) for c in p["columns"]])
    else:
        cols = p["columns"]
    return pd.DataFrame(p["rows"], columns=cols)


def _format_out(out):
    return {
        "columns": [str(c) for c in out.columns.tolist()],
        "rows": [[None if v is None else str(v) for v in row] for row in out.values.tolist()],
        "index": [str(i) for i in out.index.tolist()],
    }


def observed(p):
    import pandas as pd

    df = _build_df(p, pd)
    id_vars = [tuple(c) for c in p["id_vars"]] if p["multiindex"] else p["id_vars"]
    value_vars = ([tuple(c) for c in p["value_vars"]] if (p["multiindex"] and p["value_vars"] is not None)
                  else p["value_vars"])
    kw = {
        "id_vars": id_vars,
        "value_vars": value_vars,
        "var_name": p["var_name"],
        "value_name": p["value_name"],
        "ignore_index": p["ignore_index"],
    }
    out = df.melt(**kw) if p["func"] == "df.melt" else pd.melt(df, **kw)
    return _format_out(out)


def expected(p):
    cols = [tuple(c) for c in p["columns"]] if p["multiindex"] else list(p["columns"])
    id_vars = [tuple(c) for c in p["id_vars"]] if p["multiindex"] else list(p["id_vars"])
    if p["value_vars"] is None:
        id_set = set(id_vars)
        value_vars = [c for c in cols if c not in id_set]
    else:
        value_vars = [tuple(c) for c in p["value_vars"]] if p["multiindex"] else list(p["value_vars"])
    col_idx = {c: i for i, c in enumerate(cols)}
    var_names = _resolved_var_names(p)
    out_cols = [str(c) for c in id_vars] + [str(v) for v in var_names] + [str(p["value_name"])]
    out_rows = []
    out_index = []
    for vc in value_vars:
        v_labels = [str(x) for x in vc] if p["multiindex"] else [str(vc)]
        for ri, row in enumerate(p["rows"]):
            r_id = [None if row[col_idx[c]] is None else str(row[col_idx[c]]) for c in id_vars]
            val = None if row[col_idx[vc]] is None else str(row[col_idx[vc]])
            out_rows.append(r_id + v_labels + [val])
            out_index.append(str(len(out_index)) if p["ignore_index"] else str(ri))
    return {"columns": out_cols, "rows": out_rows, "index": out_index}
