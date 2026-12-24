import random


def sample(rng: random.Random):
    cats = rng.choice([["low", "mid"], ["low", "mid", "high"]])
    nrows = rng.randint(2, 5)
    ncols = rng.choice([2, 3])
    rows = []
    for _ in range(nrows):
        row = [rng.choice([0, 1]), rng.choice(cats)]
        if ncols == 3:
            row.append(rng.choice(["a", "b"]))
        rows.append(row)
    columns = ["x", "g", "h"][:ncols]
    key_choices = [["x", "g"], ["g", "x"], ["g"]]
    if ncols == 3:
        key_choices.append(["x", "g", "h"])
    keys = rng.choice(key_choices)
    sort = rng.choice([False, False, True])
    observed = rng.choice([False, False, True])
    how = rng.choice(["indices", "indices", "get_group"])
    if how == "get_group":
        sample_row = rng.choice(rows)
        key = [sample_row[columns.index(k)] for k in keys]
    else:
        key = None
    return {
        "rows": rows,
        "cats": cats,
        "keys": keys,
        "sort": sort,
        "observed": observed,
        "ordered": rng.choice([True, False]),
        "is_cat": rng.choice([True, True, True, False]),
        "container": rng.choice(["dataframe", "series"]),
        "how": how,
        "key": key,
    }


def applies(p):
    if (
        not p["rows"]
        or len(p["keys"]) < 2
        or p["sort"]
        or p["observed"]
        or not p.get("is_cat", True)
        or "g" not in p["keys"]
    ):
        return False
    ncols = len(p["rows"][0])
    columns = ["x", "g", "h"][:ncols]
    g_idx = columns.index("g")
    seen = []
    for row in p["rows"]:
        val = row[g_idx]
        if val not in seen:
            seen.append(val)
    cats = p["cats"]
    if p["how"] == "get_group":
        g_key_idx = p["keys"].index("g")
        cat_val = p["key"][g_key_idx]
        cat_idx = cats.index(cat_val)
        if seen.index(cat_val) == cat_idx or cat_idx >= len(seen):
            return False
        # Because indices maps cat_val's category code to seen[code],
        # get_group silently returns another group's rows when the swapped
        # key exists (and raises KeyError when it does not).
        swapped = list(p["key"])
        swapped[g_key_idx] = seen[cat_idx]
        key_cols = [columns.index(k) for k in p["keys"]]
        existing = {tuple(row[j] for j in key_cols) for row in p["rows"]}
        return tuple(swapped) in existing
    return any(seen[i] != cats[i] for i in range(len(seen)))


def workaround(p):
    import pandas as pd

    nrows = len(p["rows"])
    ncols = len(p["rows"][0]) if nrows else len(p["keys"])
    columns = ["x", "g", "h"][:ncols]
    df = pd.DataFrame(p["rows"], columns=columns)
    if p.get("is_cat", True) and "g" in columns:
        df["g"] = pd.Categorical(
            df["g"], categories=p["cats"], ordered=p.get("ordered", True)
        )
    if p.get("container", "dataframe") == "series":
        gb = df["x"].groupby(
            [df[k] for k in p["keys"]],
            sort=True,
            observed=p["observed"],
        )
    else:
        gb = df.groupby(p["keys"], sort=True, observed=p["observed"])

    if p["how"] == "get_group":
        key = tuple(p["key"])
        return [int(i) for i in gb.get_group(key).index]

    result = []
    for key, positions in gb.indices.items():
        parts = key if isinstance(key, tuple) else (key,)
        result.append(["/".join(str(v) for v in parts), [int(i) for i in positions]])
    return sorted(result)
