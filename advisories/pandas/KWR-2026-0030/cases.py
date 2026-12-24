"""pd.concat and CategoricalIndex.append relabel unordered CategoricalIndexes whose category orders differ (GH#24845)."""


def cases():
    return [
        ("two frames, categories reversed", True,
         {"idx1": ["a", "a"], "cats1": ["a", "b"],
          "idx2": ["b", "b"], "cats2": ["b", "a"], "op": "df_concat"}),
        ("three frames, third reversed", True,
         {"idx1": ["a", "b"], "cats1": ["a", "b"],
          "idx2": ["a", "b"], "cats2": ["a", "b"],
          "idx3": ["b", "a"], "cats3": ["b", "a"], "op": "df_concat"}),
        ("three categories, second rotated", True,
         {"idx1": ["x", "y"], "cats1": ["x", "y", "z"],
          "idx2": ["z", "x"], "cats2": ["z", "x", "y"], "op": "df_concat"}),
        ("Series concat, categories reversed", True,
         {"idx1": ["a"], "cats1": ["a", "b"],
          "idx2": ["b"], "cats2": ["b", "a"], "op": "ser_concat"}),
        ("CategoricalIndex.append, categories reversed", True,
         {"idx1": ["a", "a"], "cats1": ["a", "b"],
          "idx2": ["b", "b"], "cats2": ["b", "a"], "op": "index_append"}),
        ("DataFrame axis=1 column concat, reversed", True,
         {"idx1": ["a", "b"], "cats1": ["a", "b"],
          "idx2": ["b", "a"], "cats2": ["b", "a"], "op": "df_concat_cols"}),
        ("same category order", False,
         {"idx1": ["a", "a"], "cats1": ["a", "b"],
          "idx2": ["b", "b"], "cats2": ["a", "b"], "op": "df_concat"}),
        ("plain object indexes", False,
         {"idx1": ["a", "a"], "cats1": None,
          "idx2": ["b", "b"], "cats2": None, "op": "df_concat"}),
        ("later index only uses unchanged category position", False,
         {"idx1": ["a"], "cats1": ["a", "b", "c"],
          "idx2": ["a"], "cats2": ["a", "c", "b"], "op": "df_concat"}),
        ("single frame, no concat", False,
         {"idx1": ["a", "b"], "cats1": ["a", "b"], "op": "df_concat"}),
    ]


def observed(p):
    import pandas as pd

    op = p.get("op", "df_concat")
    items = []
    for i in (1, 2, 3):
        if f"idx{i}" not in p:
            continue
        vals = p[f"idx{i}"]
        cats = p[f"cats{i}"]
        ordered = p.get(f"ordered{i}", False)
        index = pd.Index(vals) if cats is None else pd.CategoricalIndex(vals, categories=cats, ordered=ordered)
        items.append((i, index))

    if op == "index_append":
        out_idx = items[0][1].append([idx for _, idx in items[1:]]) if len(items) > 1 else items[0][1]
        return [None if pd.isna(v) else (str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)) for v in out_idx.tolist()]
    if op == "ser_concat":
        sers = [pd.Series(list(range(len(idx))), index=idx, dtype=float) for _, idx in items]
        out = pd.concat(sers, ignore_index=p.get("ignore_index", False))
        return [None if pd.isna(v) else (str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)) for v in out.index.tolist()]
    if op == "df_concat_cols":
        frames = [pd.DataFrame([list(range(len(idx)))], columns=idx) for _, idx in items]
        out = pd.concat(frames, axis=1, ignore_index=p.get("ignore_index", False))
        return [None if pd.isna(v) else (str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)) for v in out.columns.tolist()]
    frames = [pd.DataFrame({"A": [i] * len(idx)}, index=idx) for i, idx in items]
    out = pd.concat(frames, ignore_index=p.get("ignore_index", False))
    return [None if pd.isna(v) else (str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)) for v in out.index.tolist()]


def expected(p):
    if p.get("ignore_index", False):
        total = sum(len(p[f"idx{i}"]) for i in (1, 2, 3) if f"idx{i}" in p)
        return [str(k) for k in range(total)]
    labels = []
    for i in (1, 2, 3):
        if f"idx{i}" in p:
            labels.extend(None if v is None else str(v) for v in p[f"idx{i}"])
    return labels
