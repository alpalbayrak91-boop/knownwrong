"""Multi-key categorical groupby can misalign group labels and row positions."""


def cases():
    return [
        # First-appearance order (mid, low) differs from category order (low, mid).
        ("get_group, two keys, sort=False", True,
         {"rows": [[0, "mid"], [0, "low"], [1, "mid"], [1, "low"]],
          "cats": ["low", "mid"], "keys": ["x", "g"],
          "sort": False, "observed": False,
          "key": [0, "low"], "how": "get_group"}),
        ("indices, two keys, sort=False", True,
         {"rows": [[0, "mid"], [0, "low"], [1, "mid"], [1, "low"]],
          "cats": ["low", "mid"], "keys": ["x", "g"],
          "sort": False, "observed": False,
          "key": None, "how": "indices"}),
        ("get_group, three keys, sort=False", True,
         {"rows": [[0, "mid", "a"], [0, "low", "a"],
                   [1, "mid", "a"], [1, "low", "a"]],
          "cats": ["low", "mid"], "keys": ["x", "g", "h"],
          "sort": False, "observed": False,
          "key": [1, "low", "a"], "how": "get_group"}),

        # Near misses: change exactly one part of the triggering condition.
        ("get_group, sort=True", False,
         {"rows": [[0, "mid"], [0, "low"], [1, "mid"], [1, "low"]],
          "cats": ["low", "mid"], "keys": ["x", "g"],
          "sort": True, "observed": False,
          "key": [0, "low"], "how": "get_group"}),
        ("indices, single categorical key", False,
         {"rows": [[0, "mid"], [0, "low"], [1, "mid"], [1, "low"]],
          "cats": ["low", "mid"], "keys": ["g"],
          "sort": False, "observed": False,
          "key": None, "how": "indices"}),
        ("get_group, appearance order equals category order", False,
         {"rows": [[0, "low"], [0, "mid"], [1, "low"], [1, "mid"]],
          "cats": ["low", "mid"], "keys": ["x", "g"],
          "sort": False, "observed": False,
          "key": [0, "low"], "how": "get_group"}),
    ]


def _group_name(values):
    # str(np.int64(0)) and str(0) are both "0", making labels release-stable.
    return "/".join(str(value) for value in values)


def observed(p):
    import pandas as pd

    columns = ["x", "g", "h"][:len(p["rows"][0])]
    df = pd.DataFrame(p["rows"], columns=columns)
    df["g"] = pd.Categorical(df["g"], categories=p["cats"], ordered=True)
    gb = df.groupby(p["keys"], sort=p["sort"], observed=p["observed"])

    if p["how"] == "get_group":
        key = tuple(p["key"])
        if len(p["keys"]) == 1:
            key = key[0]
        return [int(i) for i in gb.get_group(key).index]

    result = []
    for key, positions in gb.indices.items():
        parts = key if isinstance(key, tuple) else (key,)
        result.append([_group_name(parts), [int(i) for i in positions]])
    return sorted(result)


def expected(p):
    # The documented indices value is a "dict {group name -> group indices}",
    # and get_group returns the group with the supplied name. A row's group is
    # determined directly by its grouping-key values, independently of category
    # ordering, so compute those row positions from the input.
    columns = ["x", "g", "h"][:len(p["rows"][0])]
    key_columns = [columns.index(key) for key in p["keys"]]
    groups = {}
    for i, row in enumerate(p["rows"]):
        label = tuple(row[j] for j in key_columns)
        groups.setdefault(_group_name(label), []).append(i)

    if p["how"] == "get_group":
        return groups[_group_name(tuple(p["key"]))]

    # Every key combination is present in the indices payload, so there are no
    # empty, unobserved categorical groups to add.
    return sorted([[name, positions] for name, positions in groups.items()])
