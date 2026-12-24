import random


def sample(rng: random.Random):
    n = rng.choice([1, 2, 3, 4])
    builders = ["index", "from_tuples", "from_arrays", "plain_tuple_index"]
    if n >= 2:
        builders.append("df_index")
    builder = rng.choice(builders)
    op = rng.choice(["eq", "ne"])
    reflected = rng.choice([False, True])
    str_only = rng.random() < 0.45

    pool_str = ["a", "b", "c", "d", "x", "y"]
    pool_int = [1, 2, 3, 4, 5, 6]

    items = []
    for _ in range(n):
        row = []
        for j in range(n):
            if str_only or j % 2 == 0:
                row.append(rng.choice(pool_str))
            else:
                row.append(rng.choice(pool_int))
        items.append(row)

    if n >= 2 and rng.random() < 0.2:
        items[-1] = list(items[0])

    mode = rng.choices(["present_tuple", "absent_tuple", "scalar_str"], weights=[55, 30, 15], k=1)[0]
    if mode == "present_tuple":
        probe = list(rng.choice(items))
    elif mode == "absent_tuple":
        probe = ["z"] + [99 if (not str_only and j % 2 == 1) else "q" for j in range(1, n)]
    else:
        items = [[rng.choice(pool_str) for _ in range(n)] for _ in range(n)]
        probe = rng.choice(["a", "z"])

    return {
        "builder": builder,
        "op": op,
        "reflected": reflected,
        "items": items,
        "probe": probe,
    }


def applies(p):
    if p["builder"] == "plain_tuple_index":
        return False
    if p["builder"] == "df_index" and len(p["items"][0]) == 1:
        return False
    if not isinstance(p["probe"], list):
        return False
    if len(p["probe"]) != len(p["items"]):
        return False
    return p["probe"] in p["items"]


def workaround(p):
    import pandas as pd

    tuples = [tuple(row) for row in p["items"]]
    probe = tuple(p["probe"])
    if p["builder"] == "index":
        idx = pd.Index(tuples, tupleize_cols=True)
    elif p["builder"] == "from_tuples":
        idx = pd.MultiIndex.from_tuples(tuples)
    elif p["builder"] == "from_arrays":
        arrays = [[row[j] for row in tuples] for j in range(len(tuples[0]))]
        idx = pd.MultiIndex.from_arrays(arrays)
    elif p["builder"] == "df_index":
        cols = {f"c{j}": [row[j] for row in tuples] for j in range(len(tuples[0]))}
        idx = pd.DataFrame(cols).set_index(list(cols.keys())).index
    else:
        idx = pd.Index(tuples, tupleize_cols=False)

    mask = idx.isin([probe])
    if p["op"] == "ne":
        mask = ~mask
    return [bool(value) for value in mask]
