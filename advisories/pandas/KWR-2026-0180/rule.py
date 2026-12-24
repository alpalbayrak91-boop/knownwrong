import random

DTYPES = ("int64[pyarrow]", "float64[pyarrow]", "string[pyarrow]", "bool[pyarrow]")
OPS = ("s_item", "s_iloc", "s_loc", "df_iloc", "df_loc")


def sample(rng: random.Random):
    dtype = rng.choice(DTYPES)
    op = rng.choice(OPS)
    box = rng.choice(["list", "ndarray", "index"])
    n = rng.randint(4, 6)

    if dtype.startswith("int"):
        data = list(range(n))
        pool = [10, 20, 30, 40, 50]
    elif dtype.startswith("float"):
        data = [i + 0.5 for i in range(n)]
        pool = [10.5, 20.5, 30.5, 40.5]
    elif dtype.startswith("string"):
        data = [f"r{i}" for i in range(n)]
        pool = ["u", "v", "w", "z"]
    else:
        data = [False for _ in range(n)]
        pool = [True, False]

    positions = [rng.randrange(n) for _ in range(rng.randint(1, 5))]
    if rng.random() < 0.45 and len(positions) >= 2:
        positions[rng.randrange(len(positions))] = rng.choice(positions)

    use_neg = op in ("s_iloc", "df_iloc") and rng.random() < 0.45
    idx = [p - n if (use_neg and rng.random() < 0.5) else p for p in positions]

    r = rng.random()
    if r < 0.15:
        vals = rng.choice(pool)
    elif r < 0.45:
        vals = [rng.choice(pool) for _ in positions]
    else:
        val_map = {pos: rng.choice(pool) for pos in set(positions)}
        vals = [val_map[pos] for pos in positions]

    return {"dtype": dtype, "op": op, "box": box, "data": data, "idx": idx, "vals": vals}


def applies(p):
    if not isinstance(p["vals"], list):
        return False
    n = len(p["data"])
    positions = [i + n if i < 0 else i for i in p["idx"]]
    first_val = {}
    counts = {}
    for pos, v in zip(positions, p["vals"]):
        if pos not in first_val:
            first_val[pos] = v
        counts[pos] = counts.get(pos, 0) + 1
    repeated = [pos for pos, c in counts.items() if c >= 2]
    if not repeated:
        return False
    r_min = min(repeated)
    has_inconsistent_repeat = any(v != first_val[pos] for pos, v in zip(positions, p["vals"]))
    return has_inconsistent_repeat or any(pos > r_min and first_val[pos] != first_val[r_min] for pos in first_val)


def workaround(p):
    import numpy as np
    import pandas as pd

    n = len(p["data"])
    if isinstance(p["vals"], list):
        pairs = {}
        for i, v in zip(p["idx"], p["vals"]):
            key = (i + n if i < 0 else i) if p["op"] in ("s_iloc", "df_iloc") else i
            if key not in pairs:
                pairs[key] = v
        raw_idx, vals = list(pairs.keys()), list(pairs.values())
    else:
        raw_idx, vals = list(dict.fromkeys(p["idx"])), p["vals"]

    idx = np.array(raw_idx) if p["box"] == "ndarray" else (pd.Index(raw_idx) if p["box"] == "index" else raw_idx)
    s = pd.Series(p["data"], dtype=p["dtype"])
    if p["op"] == "s_item":
        s[idx] = vals
        out = s.tolist()
    elif p["op"] == "s_iloc":
        s.iloc[idx] = vals
        out = s.tolist()
    elif p["op"] == "s_loc":
        s.loc[idx] = vals
        out = s.tolist()
    else:
        df = pd.DataFrame({"a": s, "b": list(range(n))})
        if p["op"] == "df_iloc":
            df.iloc[idx, 0] = vals
        else:
            df.loc[idx, "a"] = vals
        out = df["a"].tolist()

    if p["dtype"].startswith("int"):
        return [int(v) for v in out]
    if p["dtype"].startswith("float"):
        return [float(v) for v in out]
    if p["dtype"].startswith("bool"):
        return [bool(v) for v in out]
    return [str(v) for v in out]
