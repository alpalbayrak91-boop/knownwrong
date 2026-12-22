"""DataFrame.value_counts(dropna=False) mislabels nulls in a grouped PyArrow dictionary column."""


def cases():
    return [
        ("null in dict col, null in string col", True,
         {"rows": [["a1", "b1", "c1", "d1"], ["a2", None, "c2", None]],
          "dict_col": "D", "dropna": False}),
        ("null in dict col, repeated", True,
         {"rows": [["a1", "b1", "c1", "d1"], ["a2", None, "c2", None],
                   ["a2", None, "c2", None]],
          "dict_col": "D", "dropna": False}),
        ("null row matches a genuine row in the other grouping columns", True,
         {"rows": [["a1", "b1", "c1", "d1"], ["a1", "b1", "c1", None]],
          "dict_col": "D", "dropna": False}),
        ("null only in the dictionary column", True,
         {"rows": [["a1", "b1", "c1", "d1"], ["a2", "b2", "c2", None]],
          "dict_col": "D", "dropna": False}),
        ("dropna=True drops the null row", False,
         {"rows": [["a1", "b1", "c1", "d1"], ["a2", None, "c2", None]],
          "dict_col": "D", "dropna": True}),
        ("no nulls anywhere", False,
         {"rows": [["a1", "b1", "c1", "d1"], ["a2", "b2", "c2", "d2"]],
          "dict_col": "D", "dropna": False}),
        ("null only in a string column, dict col complete", False,
         {"rows": [["a1", "b1", "c1", "d1"], ["a2", None, "c2", "d2"]],
          "dict_col": "D", "dropna": False}),
        ("dictionary column containing a null is not grouped", False,
         {"rows": [["a1", "b1", "c1", "d1"], ["a2", "b2", "c2", None]],
          "dict_col": "D", "dropna": False, "subset": ["A", "B"]}),
    ]


def observed(p):
    import pandas as pd
    import pyarrow as pa

    cols = ["A", "B", "C", "D"]
    data = {c: [r[i] for r in p["rows"]] for i, c in enumerate(cols)}
    df = pd.DataFrame(data)
    for c in cols:
        if c == p["dict_col"]:
            df[c] = df[c].astype(pd.ArrowDtype(pa.dictionary(pa.int32(), pa.utf8())))
        else:
            df[c] = df[c].astype(pd.ArrowDtype(pa.string()))

    subset = p.get("subset")
    if subset is None:
        counts = df.value_counts(dropna=p["dropna"])
    else:
        counts = df.value_counts(subset=subset, dropna=p["dropna"])

    # Return index labels and counts as plain data, representing nulls as None.
    out = []
    for key, n in zip(counts.index.tolist(), counts.tolist()):
        if not isinstance(key, tuple):
            key = (key,)
        labels = [None if v is None or v is pd.NA else str(v) for v in key]
        out.append(labels + [int(n)])
    return out


def expected(p):
    # pandas documents value_counts as "counts of unique rows in the DataFrame";
    # dropna is documented as "Don't include counts of rows that contain NA
    # values". Thus dropna=False tallies every row and retains each null label,
    # while dropna=True skips rows having a null in a selected grouping column.
    cols = ["A", "B", "C", "D"]
    subset = p.get("subset")
    idx = [cols.index(c) for c in subset] if subset is not None else list(range(len(cols)))
    tally = {}
    for row in p["rows"]:
        key = tuple(row[i] for i in idx)
        if p["dropna"] and any(v is None for v in key):
            continue
        tally[key] = tally.get(key, 0) + 1
    return [list(k) + [n] for k, n in tally.items()]


def same(a, b):
    # Sorting of equal-count combinations is not part of the contract; compare
    # the returned labels and counts as multisets. No input label is "".
    def norm(rows):
        return sorted([
            tuple("" if v is None else v for v in row[:-1]) + (row[-1],)
            for row in rows
        ])
    return norm(a) == norm(b)
