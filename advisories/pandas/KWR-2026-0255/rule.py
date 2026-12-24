import random


def sample(rng: random.Random):
    as_index = rng.choice([True, False])
    external = rng.choice([False, False, False, True])
    n_keys = 1 if external else rng.choice([1, 2])
    n_vals = rng.choice([1, 2])
    keys = ["K1", "K2"][:n_keys]
    vals = ["V1", "V2"][:n_vals]
    key_types = [rng.choice(["int", "float", "str", "bool"]) for _ in keys]
    n_rows = rng.randint(1, 6)
    rows = []
    for _ in range(n_rows):
        row = []
        for kt in key_types:
            if kt == "int":
                row.append(rng.choice([1, 2, 3]))
            elif kt == "float":
                row.append(rng.choice([1.5, 2.5, 3.5]))
            elif kt == "str":
                row.append(rng.choice(["a", "b", "c"]))
            else:
                row.append(rng.choice([True, False]))
        for _ in vals:
            row.append(float(rng.randint(1, 10)))
        rows.append(row)
    select = rng.choice([None, None, vals[:1], vals[0]]) if not external else None
    return {"rows": rows, "keys": keys, "vals": vals, "as_index": as_index,
            "select": select, "external": external}


def applies(p):
    return (not p["as_index"]) and (not p.get("external"))


def workaround(p):
    import pandas as pd

    keys, vals = p["keys"], p["vals"]
    df = pd.DataFrame(p["rows"], columns=keys + vals)
    sel = p.get("select")
    if p.get("external"):
        gb = df[vals].groupby(df[keys[0]], as_index=True)
        out = gb.describe()
    else:
        by = keys[0] if len(keys) == 1 else keys
        gb = df.groupby(by, as_index=True)
        if sel is not None:
            gb = gb[sel]
        out = gb.describe()
        if not p["as_index"]:
            out = out.reset_index()
    if isinstance(sel, str):
        columns = [str(col) for col in out.columns]
    else:
        columns = [str(col[0]) if isinstance(col, tuple) else str(col) for col in out.columns]
    return {"columns": columns, "values": out.to_numpy().tolist()}
