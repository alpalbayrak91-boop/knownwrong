import random


def sample(rng: random.Random):
    op = rng.choice(["value_counts", "groupby_size"])
    ncols = rng.choice([1, 2, 2, 3]) if op == "groupby_size" else rng.choice([2, 3])
    cols = [chr(65 + i) for i in range(ncols)]
    nrows = rng.randint(1, 6)
    dict_cols = [c for c in cols if rng.random() < 0.5]
    if not dict_cols and rng.random() < 0.7:
        dict_cols = [rng.choice(cols)]
    ordered = rng.random() < 0.4
    other_arrow = rng.random() < 0.6
    dropna = rng.random() < 0.3
    if op == "groupby_size":
        sub_k = rng.randint(1, ncols)
        subset = rng.sample(cols, sub_k)
    elif ncols == 3 and rng.random() < 0.4:
        subset = rng.sample(cols, 2)
    else:
        subset = list(cols)
    pools = [["a1", "a2", "", None], ["b1", "b2", "", None], ["c1", "c2", "", None]]
    rows = []
    for _ in range(nrows):
        rows.append([rng.choice(pools[j]) for j in range(ncols)])
    return {
        "op": op,
        "rows": rows,
        "dict_cols": dict_cols,
        "ordered": ordered,
        "other_arrow": other_arrow,
        "dropna": dropna,
        "subset": subset,
    }


def applies(p):
    if p["dropna"]:
        return False
    if p["op"] == "value_counts" and len(p["subset"]) < 2:
        return False
    if len(p["subset"]) < 1:
        return False
    ncols = len(p["rows"][0])
    cols = [chr(65 + i) for i in range(ncols)]
    dict_cols = set(p["dict_cols"])
    for c in p["subset"]:
        if c in dict_cols:
            ci = cols.index(c)
            if any(row[ci] is None for row in p["rows"]):
                return True
    return False


def workaround(p):
    import pandas as pd
    import pyarrow as pa

    ncols = len(p["rows"][0])
    cols = [chr(65 + i) for i in range(ncols)]
    df = pd.DataFrame({c: [r[i] for r in p["rows"]] for i, c in enumerate(cols)})
    dict_cols = set(p["dict_cols"])
    ordered = p.get("ordered", False)
    other_arrow = p.get("other_arrow", True)
    for c in cols:
        if c in dict_cols:
            df[c] = df[c].astype(pd.ArrowDtype(pa.dictionary(pa.int32(), pa.utf8(), ordered=ordered)))
            df[c] = df[c].astype(pd.ArrowDtype(pa.string()))
        elif other_arrow:
            df[c] = df[c].astype(pd.ArrowDtype(pa.string()))
    subset = p["subset"]
    if p["op"] == "groupby_size":
        res = df.groupby(subset, dropna=p["dropna"], observed=True).size()
    else:
        res = df.value_counts(subset=subset, dropna=p["dropna"])
    out = []
    for key, n in zip(res.index.tolist(), res.tolist()):
        if not isinstance(key, tuple):
            key = (key,)
        labels = [None if pd.isna(v) else str(v) for v in key]
        out.append(labels + [int(n)])
    return out
