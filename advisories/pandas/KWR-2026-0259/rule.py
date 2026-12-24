import random


def sample(rng: random.Random):
    func = rng.choice(["df.melt", "pd.melt"])
    ignore_index = rng.choice([True, False])
    multiindex = rng.random() < 0.25
    n_rows = rng.choice([0, 1, 1, 2, 3])

    if multiindex:
        cols = [["id", ""], ["g1", "a"], ["g2", "b"]]
        if rng.random() < 0.3:
            cols.append(["g3", "c"])
        rows = [[rng.randint(1, 9) for _ in cols] for _ in range(n_rows)]
        id_vars = [["id", ""]]
        value_vars = None if rng.random() < 0.5 else cols[1:rng.randint(2, len(cols))]
        if n_rows == 0:
            var_choice = rng.choice([None, ["v0", "v1"]])
        else:
            var_choice = rng.choice([
                None,
                ["v0", "v1"],
                ["x", "x"],
                ["x", "value"],
                ["value", "v1"],
            ])
        value_name = rng.choice(["value", "val"])
        return {
            "func": func, "columns": cols, "rows": rows,
            "id_vars": id_vars, "value_vars": value_vars,
            "var_name": var_choice, "value_name": value_name,
            "ignore_index": ignore_index, "multiindex": True,
        }

    base_cols = rng.choice([
        ["id", "a", "b"],
        ["id", "variable", "a", "b"],
        ["k", "a", "b", "c"],
        ["id", "variable", "a"],
    ])
    rows = [[rng.randint(1, 9) for _ in base_cols] for _ in range(n_rows)]
    max_id = 2 if len(base_cols) >= 3 else 1
    n_id = rng.randint(0, max_id)
    id_vars = rng.sample(base_cols, n_id)
    remaining = [c for c in base_cols if c not in id_vars]
    if rng.random() < 0.1 and n_rows > 0 and len(id_vars) > 0:
        value_vars = []
    else:
        value_vars = None if rng.random() < 0.5 else rng.sample(remaining, rng.randint(1, len(remaining)))
    # Choose value_name that does not already exist in base_cols (existing value_name in df.columns already raises)
    val_candidates = [v for v in ["value", "variable", "x", "val"] if v not in base_cols]
    value_name = rng.choice(val_candidates)
    if n_rows == 0 or (value_vars is not None and len(value_vars) == 0):
        # Avoid colliding var_name on empty output because 3.1.0 raises on it while 3.0.6 matches expected
        safe_vars = [v for v in ["v_out", "metric"] if v not in id_vars and v != value_name]
        var_name = rng.choice(safe_vars)
    else:
        var_candidates = [None, "variable", "value", "x", "var"] + base_cols
        var_name = rng.choice(var_candidates)
    return {
        "func": func, "columns": base_cols, "rows": rows,
        "id_vars": id_vars, "value_vars": value_vars,
        "var_name": var_name, "value_name": value_name,
        "ignore_index": ignore_index, "multiindex": False,
    }


def _resolved_var_names(p):
    if p["var_name"] is not None:
        return list(p["var_name"]) if isinstance(p["var_name"], list) else [p["var_name"]]
    if p["multiindex"]:
        return ["variable_{}".format(i) for i in range(len(p["columns"][0]))]
    return ["variable"]


def applies(p):
    if not p["rows"]:
        return False
    cols = [tuple(c) for c in p["columns"]] if p["multiindex"] else list(p["columns"])
    id_names = [tuple(c) for c in p["id_vars"]] if p["multiindex"] else list(p["id_vars"])
    if p["value_vars"] is None:
        value_vars = [c for c in cols if c not in set(id_names)]
    else:
        value_vars = [tuple(c) for c in p["value_vars"]] if p["multiindex"] else list(p["value_vars"])
    if not value_vars:
        return False
    val_name = p["value_name"]
    if not p["multiindex"] and val_name in cols:
        return False
    var_names = _resolved_var_names(p)
    all_out = list(id_names) + list(var_names) + [val_name]
    if len(all_out) == len(set(all_out)):
        return False
    return any(all_out.count(v) > 1 for v in var_names)


def workaround(p):
    import pandas as pd

    cols = [tuple(c) for c in p["columns"]] if p["multiindex"] else list(p["columns"])
    df = pd.DataFrame(p["rows"], columns=(pd.MultiIndex.from_tuples(cols) if p["multiindex"] else cols))
    id_vars = [tuple(c) for c in p["id_vars"]] if p["multiindex"] else list(p["id_vars"])
    value_vars = ([tuple(c) for c in p["value_vars"]] if (p["multiindex"] and p["value_vars"] is not None)
                  else p["value_vars"])
    var_names = _resolved_var_names(p)
    tmp_vars = ["__kw_var_{}__".format(i) for i in range(len(var_names))]
    tmp_arg = tmp_vars if p["multiindex"] else tmp_vars[0]
    tmp_val = "__kw_val__"
    kw = {
        "id_vars": id_vars,
        "value_vars": value_vars,
        "var_name": tmp_arg,
        "value_name": tmp_val,
        "ignore_index": p["ignore_index"],
    }
    out = df.melt(**kw) if p["func"] == "df.melt" else pd.melt(df, **kw)
    orig_cols = [c for c in id_vars] + var_names + [p["value_name"]]
    out.columns = orig_cols
    return {
        "columns": [str(c) for c in out.columns.tolist()],
        "rows": [[None if v is None else str(v) for v in row] for row in out.values.tolist()],
        "index": [str(i) for i in out.index.tolist()],
    }
