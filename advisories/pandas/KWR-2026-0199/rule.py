import random


def sample(rng: random.Random):
    nrows = rng.randint(1, 3)
    ncols = rng.randint(1, 4)
    col_names = [f"s{j + 1}" for j in range(ncols)]
    rows = []
    base_year = rng.randint(2000, 2020)
    constant_rows = rng.random() < 0.2
    for r in range(nrows):
        for j, c in enumerate(col_names):
            if constant_rows:
                rows.append([r, c, base_year + r])
            else:
                rows.append([r, c, base_year + r * 10 + j])

    source = rng.choice(["unstack", "pivot", "transpose", "dict"])
    op = rng.choice(["reindex", "getitem", "loc", "iloc", "take", "drop"])
    as_str = rng.choice([False, False, False, True])

    if op == "drop":
        k = rng.randint(1, ncols)
        cols = sorted(rng.sample(col_names, k))
    elif op == "reindex":
        mode = rng.choice(["subset", "reorder", "same", "first", "absent", "mixed_absent"])
        if mode == "same":
            cols = list(col_names)
        elif mode == "first":
            cols = [col_names[0]]
        elif mode == "absent":
            cols = ["s9"]
        elif mode == "mixed_absent":
            cols = [col_names[-1], "s9"]
        elif mode == "reorder" and ncols >= 2:
            cols = list(reversed(col_names))
        else:
            k = rng.randint(1, ncols)
            cols = rng.sample(col_names, k)
    else:
        mode = rng.choice(["subset", "reorder", "same", "first"])
        if mode == "same":
            cols = list(col_names)
        elif mode == "first":
            cols = [col_names[0]]
        elif mode == "reorder" and ncols >= 2:
            cols = list(reversed(col_names))
        else:
            k = rng.randint(1, ncols)
            cols = rng.sample(col_names, k)

    return {
        "source": source,
        "op": op,
        "rows": rows,
        "cols": cols,
        "as_str": as_str,
    }


def applies(p):
    if p["as_str"] or p["source"] == "dict":
        return False
    a_labels = sorted({r[0] for r in p["rows"]})
    if p["source"] == "transpose" and len(a_labels) > 1:
        return False
    orig_cols = sorted({r[1] for r in p["rows"]})
    if len(orig_cols) < 2:
        return False
    cols = p["cols"]
    if p["op"] == "reindex" and cols == orig_cols:
        return False
    existing_non_first = [c for c in cols if c in orig_cols and c != orig_cols[0]]
    if not existing_non_first:
        return False
    table = {(r[0], r[1]): r[2] for r in p["rows"]}
    first_col = orig_cols[0]
    for c in existing_non_first:
        for a in a_labels:
            if table.get((a, c)) != table.get((a, first_col)):
                return True
    return False


def workaround(p):
    import pandas as pd

    a_labels = sorted({r[0] for r in p["rows"]})
    b_labels = sorted({r[1] for r in p["rows"]})
    table = {(r[0], r[1]): r[2] for r in p["rows"]}
    df = pd.DataFrame(p["rows"], columns=["A", "B", "C"])
    if p["as_str"]:
        df["C"] = df["C"].astype(str)
    else:
        df["C"] = [pd.Period(y, freq="Y") for y in df["C"]]
    if p["source"] == "pivot":
        wide = df.pivot(index="A", columns="B", values="C")
    elif p["source"] == "transpose":
        wide = pd.DataFrame({
            a: pd.Series(
                [
                    (None if table.get((a, b)) is None else str(table[(a, b)]))
                    if p["as_str"]
                    else (pd.NaT if table.get((a, b)) is None else pd.Period(table[(a, b)], freq="Y"))
                    for b in b_labels
                ],
                index=b_labels,
            )
            for a in a_labels
        }).T
    else:
        wide = df.set_index(["A", "B"])["C"].unstack("B")

    wide = pd.DataFrame({c: wide[c] for c in wide.columns}, index=wide.index)

    op = p["op"]
    cols = p["cols"]
    if op == "reindex":
        out = wide.reindex(columns=cols)
    elif op == "getitem":
        out = wide[cols]
    elif op == "loc":
        out = wide.loc[:, cols]
    elif op == "iloc":
        pos = [list(wide.columns).index(c) for c in cols]
        out = wide.iloc[:, pos]
    elif op == "take":
        pos = [list(wide.columns).index(c) for c in cols]
        out = wide.take(pos, axis=1)
    else:
        to_drop = [c for c in wide.columns if c not in cols]
        out = wide.drop(columns=to_drop)

    res = {}
    for c in out.columns:
        vals = []
        for v in out[c].tolist():
            if v is None or v != v:
                vals.append(None)
            elif p["as_str"]:
                vals.append(str(v))
            else:
                vals.append(int(v.year))
        res[str(c)] = vals
    return res
