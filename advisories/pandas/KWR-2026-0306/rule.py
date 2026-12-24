import random


def sample(rng: random.Random):
    cols = rng.choice([["D", "B", "C", "A"], ["B", "C", "A"], ["D", "B"]])
    nrows = rng.choice([1, 2, 3])
    pool = cols + ["E", "F", "X"]
    klen = rng.randint(1, 5)
    key = [rng.choice(pool) for _ in range(klen)]
    # Ensure at least one row is selected (all-False raises in pandas with DataFrame RHS).
    if nrows == 1:
        rows = [True]
    else:
        rows = [rng.choice([True, False]) for _ in range(nrows)]
        if not any(rows):
            rows[rng.randrange(nrows)] = True
    return {
        "columns": cols,
        "nrows": nrows,
        "dtype": rng.choice([None, "float64", "Int64", "object"]),
        "key": key,
        "rows": rows,
        "value": rng.choice(["frame", "scalar"]),
    }


def applies(p):
    cols = list(p.get("columns", ["D", "B", "C", "A"]))
    col_set = set(cols)
    key = p["key"]
    has_new = any(k not in col_set for k in key)
    seen = set()
    dup_existing = set()
    for k in key:
        if k in col_set and k in seen:
            dup_existing.add(k)
        seen.add(k)
    if not (has_new and dup_existing and p.get("nrows", 3) > 0):
        return False
    # The shifted indexer corrupts columns positioned after the first
    # duplicated existing column, or unselected rows of a duplicated column.
    # If every row is selected and every column after the duplicate is also
    # assigned, the assignment overwrites the shifted values.
    key_set = set(key)
    first_dup_pos = min(cols.index(c) for c in dup_existing)
    has_unselected = not all(p["rows"])
    has_untouched_after = any(c not in key_set for c in cols[first_dup_pos + 1:])
    return has_unselected or has_untouched_after


def workaround(p):
    import numbers
    import pandas as pd

    cols = p.get("columns", ["D", "B", "C", "A"])
    nrows = p.get("nrows", 3)
    data = [[r * len(cols) + c + 1 for c in range(len(cols))] for r in range(nrows)]
    df = pd.DataFrame(data, columns=cols)
    if p.get("dtype"):
        df = df.astype(p["dtype"])
    rows = p["rows"]
    key = p["key"]
    for k in key:
        if k not in df.columns:
            df[k] = float("nan")
    if p.get("value", "frame") == "scalar":
        value = 99
    else:
        value = pd.DataFrame(
            [[1, 2, 3, 4], [4, 5, 6, 7], [7, 8, 9, 10]],
            columns=["A", "B", "C", "X"],
            index=[3, 2, 1],
        )
    df.loc[rows, key] = value

    out = []
    for i, c in enumerate(df.columns):
        vals = []
        for v in df.iloc[:, i].tolist():
            if isinstance(v, bool):
                vals.append(v)
            elif v is None or pd.isna(v):
                vals.append(None)
            elif isinstance(v, numbers.Real):
                vals.append(float(v))
            else:
                vals.append(repr(v))
        out.append([str(c), vals])
    return out
