"""pandas.DataFrame.join pairs rows by position when two CategoricalIndexes share categories in different orders."""


def cases():
    return [
        ("two categories, reversed order", True,
         {"left": ["a", "b"], "right": ["b", "a"], "left_cats": ["a", "b"], "right_cats": ["b", "a"]}),
        ("three categories, rotated order", True,
         {"left": ["x", "y", "z"], "right": ["z", "x", "y"], "left_cats": ["x", "y", "z"], "right_cats": ["z", "x", "y"]}),
        ("three categories, reversed order", True,
         {"left": ["p", "q", "r"], "right": ["r", "q", "p"], "left_cats": ["p", "q", "r"], "right_cats": ["r", "q", "p"]}),
        ("same category order", False,
         {"left": ["a", "b"], "right": ["b", "a"], "left_cats": ["a", "b"], "right_cats": ["a", "b"]}),
        ("different category sets", False,
         {"left": ["a", "b"], "right": ["b", "c"], "left_cats": ["a", "b"], "right_cats": ["b", "c"]}),
        ("plain object index", False,
         {"left": ["a", "b"], "right": ["b", "a"], "left_cats": None, "right_cats": None}),
        ("right index not monotonic in its category order", False,
         {"left": ["a", "b"], "right": ["a", "b"], "left_cats": ["a", "b"], "right_cats": ["b", "a"]}),
    ]


def observed(p):
    import pandas as pd
    if p["left_cats"] is None:
        left_index = pd.Index(p["left"])
        right_index = pd.Index(p["right"])
    else:
        left_index = pd.CategoricalIndex(p["left"], categories=p["left_cats"])
        right_index = pd.CategoricalIndex(p["right"], categories=p["right_cats"])
    df1 = pd.DataFrame({"c1": p["left"]}, index=left_index)
    df2 = pd.DataFrame({"c2": p["right"]}, index=right_index)
    result = df1.join(df2)
    # Report the right-hand value attached to each left-hand label, in left-hand row order.
    return [[str(idx), str(row["c1"]), str(row["c2"])] for idx, row in result.iterrows()]


def expected(p):
    # A join matches rows by index *label*: the row labelled L must carry the c2 value
    # stored under label L in the right frame (or NaN if that label is absent).
    right_by_label = {label: value for label, value in zip(p["right"], p["right"])}
    rows = []
    for label in p["left"]:
        rows.append([str(label), str(label), str(right_by_label.get(label, "nan"))])
    return rows
