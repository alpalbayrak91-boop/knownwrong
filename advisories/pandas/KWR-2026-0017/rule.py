import random


def sample(rng: random.Random):
    op = rng.choice(["std", "sem", "skew", "mad", "var"])
    as_index = rng.choice([False, False, True])
    if op in ("var", "mad"):
        method = "direct"
    else:
        method = rng.choice(["direct", "agg", "aggregate"])
    select = False if op in ("skew", "mad") else rng.choice([False, True])
    ddof = 1 if (method != "direct" or op in ("skew", "mad")) else rng.choice([0, 1])
    key_kind = rng.choice(["general", "zero_one", "zero_only", "one_only", "float"])
    if key_kind == "zero_one":
        kpool = [0, 1]
    elif key_kind == "zero_only":
        kpool = [0]
    elif key_kind == "one_only":
        kpool = [1]
    elif key_kind == "float":
        kpool = [0.25, 1.0, 4.0, 9.0]
    else:
        kpool = [0, 1, 2, 3, 4, 10]
    chosen_keys = rng.sample(kpool, k=rng.randint(1, min(3, len(kpool))))
    keys, vals = [], []
    for k in chosen_keys:
        m = rng.randint(2, 4)
        keys.extend([k] * m)
        vals.extend([rng.randint(-10, 20) for _ in range(m)])
    return {
        "keys": keys,
        "vals": vals,
        "op": op,
        "as_index": as_index,
        "method": method,
        "select": select,
        "ddof": ddof,
    }


def applies(p):
    if p["as_index"] or p["op"] == "var":
        return False
    op = p["op"]
    counts = {}
    for k in p["keys"]:
        counts[k] = counts.get(k, 0) + 1
    if op == "std":
        return any(k not in (0, 1, 0.0, 1.0) for k in counts)
    if op == "sem":
        return any(k not in (1, 1.0) for k in counts)
    if op == "mad":
        return any(k not in (0, 0.0) for k in counts)
    return any(k not in (0, 0.0) or n < 3 for k, n in counts.items())


def workaround(p):
    import pandas as pd

    df = pd.DataFrame({"a": p["keys"], "b": p["vals"]})
    gb = df.groupby("a", as_index=True)
    obj = gb["b"] if p.get("select", False) else gb
    op = p["op"]
    method = p.get("method", "direct")
    if method == "agg":
        result = obj.agg(op).reset_index()
    elif method == "aggregate":
        result = obj.aggregate(op).reset_index()
    elif op in ("skew", "mad"):
        result = getattr(obj, op)().reset_index()
    else:
        result = getattr(obj, op)(ddof=p.get("ddof", 1)).reset_index()
    return [
        [None if pd.isna(row[0]) else round(float(row[0]), 6),
         None if pd.isna(row[1]) else round(float(row[1]), 6)]
        for row in result[["a", "b"]].values.tolist()
    ]
