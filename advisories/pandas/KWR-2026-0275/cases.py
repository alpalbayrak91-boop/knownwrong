"""List-like .loc misreads level codes when a MultiIndex's first level is a
CategoricalIndex that retains categories absent from its values (GH#72206).
"""


def cases():
    subset_rows = [["b", 2, 2], ["c", 3, 3], ["d", 4, 4]]
    categories = ["a", "b", "c", "d"]
    return [
        ("unused category, list key b", True,
         {"rows": subset_rows, "categories": categories,
          "categorical": True, "key": ["b"]}),
        ("unused category, list key c", True,
         {"rows": subset_rows, "categories": categories,
          "categorical": True, "key": ["c"]}),
        ("unused category, two list labels", True,
         {"rows": subset_rows, "categories": categories,
          "categorical": True, "key": ["b", "c"]}),
        ("same categorical index, scalar key", False,
         {"rows": subset_rows, "categories": categories,
          "categorical": True, "key": "d"}),
        ("level values equal all categories", False,
         {"rows": [["a", 1, 1], ["b", 2, 2], ["c", 3, 3], ["d", 4, 4]],
          "categories": categories, "categorical": True, "key": ["d"]}),
        ("plain Index instead of CategoricalIndex", False,
         {"rows": subset_rows, "categories": categories,
          "categorical": False, "key": ["c"]}),
    ]


def observed(p):
    import pandas as pd

    rows = p["rows"]
    labels = [row[0] for row in rows]
    if p["categorical"]:
        level = pd.CategoricalIndex(labels, categories=p["categories"])
    else:
        level = pd.Index(labels)

    # This makes the level values and retained categories explicit. The first
    # three cases have the same index structure as the issue's filtered
    # groupby(observed=True): values b,c,d but categories a,b,c,d.
    positions = list(range(len(rows)))
    index = pd.MultiIndex(
        levels=[level, [row[1] for row in rows]],
        codes=[positions, positions],
        names=["p", "x"],
    )
    series = pd.Series([row[2] for row in rows], index=index)
    return [int(value) for value in series.loc[p["key"]].tolist()]


def expected(p):
    # Documented rule: .loc provides "Access a group of rows and columns by
    # label(s)" and accepts "A list or array of labels". Matching must therefore
    # use the visible level-0 labels, not Categorical's internal codes.
    keys = p["key"] if isinstance(p["key"], list) else [p["key"]]
    return [row[2] for row in p["rows"] if row[0] in keys]
