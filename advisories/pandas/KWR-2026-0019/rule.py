from itertools import product
import random


def sample(rng: random.Random):
    target = rng.choice(["df_rows", "df_rows", "df_cols", "series"])
    op = rng.choice(["get", "set"])
    box = rng.choice(["list", "ndarray", "index"])
    col_sel = rng.choice(["slice", "single", "list"])
    nlevels = rng.choice([1, 2, 2, 2, 3])

    if nlevels == 1:
        labels = [0, 1, 2, 3]
        if rng.random() < 0.4:
            rng.shuffle(labels)
        index = [[x] for x in labels]
        chosen = rng.sample(labels, k=rng.randint(1, 3))
        key = [chosen]
        m = len(chosen)
    elif nlevels == 2:
        pairs = [["a", 0], ["a", 1], ["a", 2], ["b", 0], ["b", 1]]
        if rng.random() < 0.35:
            pairs = [["a", 2], ["a", 0], ["a", 1], ["b", 1], ["b", 0]]
        index = pairs
        if rng.random() < 0.2:
            l0_seq = rng.sample(["a", "b"], k=2)
            key = [l0_seq, rng.choice([0, 1])]
            m = len(l0_seq)
        else:
            l0 = rng.choice(["a", "b"])
            avail = [r[1] for r in pairs if r[0] == l0]
            k = rng.randint(1, len(avail))
            chosen = rng.sample(avail, k=k)
            key = [l0, chosen]
            m = len(chosen)
    else:
        triples = [
            ["a", "x", 0], ["a", "x", 1], ["a", "x", 2],
            ["a", "y", 0], ["a", "y", 1],
            ["b", "x", 0], ["b", "y", 0],
        ]
        if rng.random() < 0.3:
            triples = [
                ["a", "y", 1], ["a", "x", 2], ["a", "x", 0],
                ["a", "y", 0], ["a", "x", 1], ["b", "x", 0],
            ]
        index = triples
        mode = rng.choice(["l2", "l1", "l0"])
        if mode == "l0":
            l0_seq = ["b", "a"]
            key = [l0_seq, "x", 0]
            m = 2
        elif mode == "l1":
            chosen = rng.sample(["x", "y"], k=rng.randint(1, 2))
            key = ["a", chosen, 0]
            m = len(chosen)
        else:
            chosen = rng.sample([0, 1, 2], k=rng.randint(1, 3))
            key = ["a", "x", chosen]
            m = len(chosen)

    values = None
    if op == "set":
        kind = rng.choice(["distinct", "distinct", "distinct", "scalar", "identical"])
        if kind == "scalar":
            values = rng.randint(50, 99)
        elif target == "series" or (target == "df_rows" and col_sel == "single"):
            v0 = rng.randint(50, 99)
            values = [v0 for _ in range(m)] if kind == "identical" else [50 + i * 7 + rng.randint(1, 5) for i in range(m)]
        elif target == "df_cols":
            c0, c1 = rng.randint(50, 70), rng.randint(71, 95)
            if kind == "identical":
                values = [[c0 for _ in range(m)], [c1 for _ in range(m)]]
            else:
                values = [[50 + i * 5 for i in range(m)], [80 + i * 5 for i in range(m)]]
        else:
            r0 = [rng.randint(50, 70), rng.randint(71, 95)]
            values = [list(r0) for _ in range(m)] if kind == "identical" else [[50 + i * 5, 80 + i * 5] for i in range(m)]

    return {
        "target": target,
        "op": op,
        "index": index,
        "key": key,
        "box": box,
        "col_sel": col_sel,
        "values": values,
    }


def applies(p):
    if len(p["index"][0]) == 1 or isinstance(p["key"][0], list):
        return False
    if not any(isinstance(k, list) for k in p["key"][1:]):
        return False
    parts = [k if isinstance(k, list) else [k] for k in p["key"]]
    entries = [tuple(r) for r in p["index"]]
    positions = [entries.index(t) for t in product(*parts)]
    if positions == sorted(positions):
        return False
    if p["op"] == "set":
        v = p["values"]
        if isinstance(v, int):
            return False
        if p["target"] == "df_cols":
            cols = list(zip(v[0], v[1]))
            if len(set(cols)) <= 1:
                return False
        elif len({tuple(x) if isinstance(x, list) else x for x in v}) <= 1:
            return False
    return True


def workaround(p):
    import pandas as pd

    n = len(p["index"])
    idx = pd.MultiIndex.from_tuples([tuple(row) for row in p["index"]])
    parts = [k if isinstance(k, list) else [k] for k in p["key"]]
    full_tuples = list(product(*parts))

    if p["target"] == "series":
        s = pd.Series([i * 10 + 1 for i in range(n)], index=idx)
        if p["op"] == "get":
            return [int(v) for v in s.loc[full_tuples].tolist()]
        s.loc[full_tuples] = p["values"]
        return [int(v) for v in s.tolist()]

    base = [[i * 10 + 1, i * 10 + 2] for i in range(n)]
    if p["target"] == "df_cols":
        df = pd.DataFrame([[r[0] for r in base], [r[1] for r in base]], columns=idx)
        if p["op"] == "get":
            return [[int(v) for v in row] for row in df.loc[:, full_tuples].values.tolist()]
        df.loc[:, full_tuples] = p["values"]
        return [[int(v) for v in row] for row in df.values.tolist()]

    df = pd.DataFrame(base, index=idx, columns=["c1", "c2"])
    cols = slice(None) if p["col_sel"] == "slice" else ("c1" if p["col_sel"] == "single" else ["c1", "c2"])
    if p["op"] == "get":
        sel = df.loc[full_tuples, cols]
        if p["col_sel"] == "single":
            return [int(v) for v in sel.tolist()]
        return [[int(v) for v in row] for row in sel.values.tolist()]
    df.loc[full_tuples, cols] = p["values"]
    return [[int(v) for v in row] for row in df.values.tolist()]
