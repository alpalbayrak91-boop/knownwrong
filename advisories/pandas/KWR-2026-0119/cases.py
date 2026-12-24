"""Multi-key categorical groupby can misalign group labels and row positions."""


def cases():
    return [
        ("get_group, two keys, sort=False", True,
         {"rows": [[0, "mid"], [0, "low"], [1, "mid"], [1, "low"]],
          "cats": ["low", "mid"], "keys": ["x", "g"],
          "sort": False, "observed": False, "ordered": True,
          "key": [0, "low"], "how": "get_group"}),
        ("indices, two keys, unordered categorical, sort=False", True,
         {"rows": [[0, "mid"], [0, "low"], [1, "mid"], [1, "low"]],
          "cats": ["low", "mid"], "keys": ["x", "g"],
          "sort": False, "observed": False, "ordered": False,
          "key": None, "how": "indices"}),
        ("indices, single row with non-first category", True,
         {"rows": [[0, "mid"]],
          "cats": ["low", "mid"], "keys": ["x", "g"],
          "sort": False, "observed": False, "ordered": True,
          "key": None, "how": "indices"}),
        ("get_group, three keys, sort=False", True,
         {"rows": [[0, "mid", "a"], [0, "low", "a"],
                   [1, "mid", "a"], [1, "low", "a"]],
          "cats": ["low", "mid"], "keys": ["x", "g", "h"],
          "sort": False, "observed": False, "ordered": True,
          "key": [1, "low", "a"], "how": "get_group"}),
        ("Series.groupby indices, two keys, sort=False", True,
         {"rows": [[0, "mid"], [0, "low"], [1, "mid"], [1, "low"]],
          "cats": ["low", "mid"], "keys": ["x", "g"],
          "sort": False, "observed": False, "ordered": True,
          "key": None, "how": "indices", "container": "series"}),
        ("get_group, sort=True", False,
         {"rows": [[0, "mid"], [0, "low"], [1, "mid"], [1, "low"]],
          "cats": ["low", "mid"], "keys": ["x", "g"],
          "sort": True, "observed": False, "ordered": True,
          "key": [0, "low"], "how": "get_group"}),
        ("indices, observed=True", False,
         {"rows": [[0, "mid"], [0, "low"], [1, "mid"], [1, "low"]],
          "cats": ["low", "mid"], "keys": ["x", "g"],
          "sort": False, "observed": True, "ordered": True,
          "key": None, "how": "indices"}),
        ("indices, single categorical key", False,
         {"rows": [[0, "mid"], [0, "low"], [1, "mid"], [1, "low"]],
          "cats": ["low", "mid"], "keys": ["g"],
          "sort": False, "observed": False, "ordered": True,
          "key": None, "how": "indices"}),
        ("get_group, appearance order equals category order", False,
         {"rows": [[0, "low"], [0, "mid"], [1, "low"], [1, "mid"]],
          "cats": ["low", "mid"], "keys": ["x", "g"],
          "sort": False, "observed": False, "ordered": True,
          "key": [0, "low"], "how": "get_group"}),
    ]


def _group_name(values):
    return "/".join(str(value) for value in values)


def observed(p):
    import pandas as pd

    nrows = len(p["rows"])
    columns = ["x", "g", "h"][:len(p["rows"][0])] if nrows else list(p["keys"])
    df = pd.DataFrame(p["rows"], columns=columns)
    if p.get("is_cat", True) and "g" in columns:
        df["g"] = pd.Categorical(
            df["g"], categories=p["cats"], ordered=p.get("ordered", True)
        )
    if p.get("container", "dataframe") == "series":
        gb = df["x"].groupby(
            [df[k] for k in p["keys"]],
            sort=p["sort"],
            observed=p["observed"],
        )
    else:
        gb = df.groupby(p["keys"], sort=p["sort"], observed=p["observed"])

    if p["how"] == "get_group":
        key = tuple(p["key"])
        return [int(i) for i in gb.get_group(key).index]

    result = []
    for key, positions in gb.indices.items():
        parts = key if isinstance(key, tuple) else (key,)
        result.append([_group_name(parts), [int(i) for i in positions]])
    return sorted(result)


def expected(p):
    nrows = len(p["rows"])
    columns = ["x", "g", "h"][:len(p["rows"][0])] if nrows else list(p["keys"])
    key_columns = [columns.index(key) for key in p["keys"]]
    groups = {}
    for i, row in enumerate(p["rows"]):
        label = tuple(row[j] for j in key_columns)
        groups.setdefault(_group_name(label), []).append(i)

    if p["how"] == "get_group":
        return groups[_group_name(tuple(p["key"]))]

    if len(p["keys"]) == 1 and p["keys"][0] == "g" and not p["observed"] and p.get("is_cat", True):
        for cat in p["cats"]:
            groups.setdefault(_group_name((cat,)), [])

    return sorted([[name, positions] for name, positions in groups.items()])
