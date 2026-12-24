"""DataFrame.value_counts and groupby(dropna=False) mislabel nulls in PyArrow dictionary columns."""


def cases():
    return [
        ("value_counts, 2 cols, null in dict col", True,
         {"op": "value_counts", "rows": [["a1", "d1"], ["a2", None]],
          "dict_cols": ["B"], "ordered": False, "dropna": False, "subset": ["A", "B"]}),
        ("value_counts, all-null dict col", True,
         {"op": "value_counts", "rows": [["a1", None], ["a2", None]],
          "dict_cols": ["B"], "ordered": False, "dropna": False, "subset": ["A", "B"]}),
        ("groupby.size, 2 cols, null in ordered dict col", True,
         {"op": "groupby_size", "rows": [["a1", "d1"], ["a2", None], ["a1", None]],
          "dict_cols": ["B"], "ordered": True, "dropna": False, "subset": ["A", "B"]}),
        ("value_counts, dropna=True drops null row", False,
         {"op": "value_counts", "rows": [["a1", "d1"], ["a2", None]],
          "dict_cols": ["B"], "ordered": False, "dropna": True, "subset": ["A", "B"]}),
        ("groupby.size, no nulls in dict col", False,
         {"op": "groupby_size", "rows": [["a1", "d1"], ["a2", "d2"]],
          "dict_cols": ["B"], "ordered": False, "dropna": False, "subset": ["A", "B"]}),
        ("value_counts, null dict col excluded from subset", False,
         {"op": "value_counts", "rows": [["a1", "b1", "d1"], ["a2", "b2", None]],
          "dict_cols": ["C"], "ordered": False, "dropna": False, "subset": ["A", "B"]}),
    ]


def _build_df(p):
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
        elif other_arrow:
            df[c] = df[c].astype(pd.ArrowDtype(pa.string()))
    return df, cols


def observed(p):
    import pandas as pd

    df, _ = _build_df(p)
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


def expected(p):
    ncols = len(p["rows"][0])
    cols = [chr(65 + i) for i in range(ncols)]
    idx = [cols.index(c) for c in p["subset"]]
    tally = {}
    for row in p["rows"]:
        key = tuple(row[i] for i in idx)
        if p["dropna"] and any(v is None for v in key):
            continue
        tally[key] = tally.get(key, 0) + 1
    return [list(k) + [n] for k, n in tally.items()]


def same(a, b):
    # Distinguish None from empty string "" so mislabeled nulls are never hidden.
    def norm(rows):
        return sorted([
            tuple((0, "") if v is None else (1, str(v)) for v in row[:-1]) + (row[-1],)
            for row in rows
        ])
    return norm(a) == norm(b)
