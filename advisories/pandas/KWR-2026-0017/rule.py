import random


def sample(rng: random.Random):
    op = rng.choice(["std", "sem", "var"])
    as_index = rng.choice([False, False, True])
    method = "direct" if op == "var" else rng.choice(["direct", "agg"])
    select = False if method == "agg" else rng.choice([False, True])
    ddof = 1 if method == "agg" else rng.choice([0, 1])
    key_kind = rng.choice(["general", "zero_one", "one_only", "float"])
    if key_kind == "zero_one":
        kpool = [0, 1]
    elif key_kind == "one_only":
        kpool = [1]
    elif key_kind == "float":
        kpool = [0.25, 1.0, 4.0]
    else:
        kpool = [0, 1, 2, 3, 4]
    chosen_keys = rng.sample(kpool, k=rng.randint(1, min(3, len(kpool))))
    keys, vals = [], []
    for k in chosen_keys:
        m = rng.randint(2, 3)
        keys.extend([k] * m)
        vals.extend([rng.randint(1, 9) for _ in range(m)])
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
    uniq = set(p["keys"])
    if p["op"] == "std":
        return any(k not in (0, 1, 0.0, 1.0) for k in uniq)
    # sem replaces numeric key k with sqrt(k)/sqrt(k) = 1.0 (or NaN for k == 0)
    return any(k not in (1, 1.0) for k in uniq)


def workaround(p):
    import pandas as pd

    df = pd.DataFrame({"a": p["keys"], "b": p["vals"]})
    gb = df.groupby("a", as_index=True)
    obj = gb["b"] if p.get("select", False) else gb
    op = p["op"]
    if p.get("method", "direct") == "agg":
        result = obj.agg(op).reset_index()
    else:
        result = getattr(obj, op)(ddof=p.get("ddof", 1)).reset_index()
    return [
        [None if pd.isna(row[0]) else round(float(row[0]), 6),
         None if pd.isna(row[1]) else round(float(row[1]), 6)]
        for row in result[["a", "b"]].values.tolist()
    ]
