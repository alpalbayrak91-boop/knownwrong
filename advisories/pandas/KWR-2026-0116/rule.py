import random


def sample(rng: random.Random):
    val_type = rng.choice(["string", "string", "int64", "float64"])
    if val_type == "string":
        pool = ["a", "b", "c", "d"]
    elif val_type == "int64":
        pool = [1, 2, 3, 4]
    else:
        pool = [1.5, 2.5, 3.5, 4.5]
    n_chunks = rng.choice([1, 2, 2, 3])
    chunks = []
    for _ in range(n_chunks):
        k = rng.randint(0, 3)
        chunk = [rng.choice(pool) for _ in range(k)]
        if k > 0 and rng.random() < 0.25:
            chunk[rng.randrange(k)] = None
        chunks.append(chunk)
    return {
        "chunks": chunks,
        "val_type": val_type,
        "sort": rng.choice([False, False, True]),
        "api": rng.choice(["series", "pd", "index"]),
    }


def applies(p):
    non_empty = [c for c in p["chunks"] if len(c) > 0]
    if len(non_empty) < 2:
        return False
    first_dict = {v for v in non_empty[0] if v is not None}
    for chunk in non_empty[1:]:
        for v in chunk:
            if v is not None and v not in first_dict:
                return True
    return False


def workaround(p):
    import pandas as pd
    import pyarrow as pa

    vtype_name = p.get("val_type", "string")
    vtype = {"string": pa.string(), "int64": pa.int64(), "float64": pa.float64()}[vtype_name]
    dt = pd.ArrowDtype(pa.dictionary(pa.int32(), vtype))
    parts = [pd.Series(c, dtype=dt) for c in p["chunks"]]
    s = parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)
    sort = p.get("sort", False)
    codes, uniques = s.astype(object).factorize(sort=sort)
    return {
        "codes": [int(c) for c in codes],
        "uniques": [None if pd.isna(u) else str(u) for u in uniques],
    }
