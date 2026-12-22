"""pd.concat of DataFrames with unordered CategoricalIndexes whose category orders differ
relabels the second frame's rows with the first frame's categories (GH#24845)."""


def cases():
    return [
        ("two frames, categories reversed",
         True,
         {"idx1": ["a", "a"], "cats1": ["a", "b"],
          "idx2": ["b", "b"], "cats2": ["b", "a"]}),
        ("three frames, third reversed",
         True,
         {"idx1": ["a", "b"], "cats1": ["a", "b"],
          "idx2": ["a", "b"], "cats2": ["a", "b"],
          "idx3": ["b", "a"], "cats3": ["b", "a"]}),
        ("three categories, second rotated",
         True,
         {"idx1": ["x", "y"], "cats1": ["x", "y", "z"],
          "idx2": ["z", "x"], "cats2": ["z", "x", "y"]}),
        ("same category order",
         False,
         {"idx1": ["a", "a"], "cats1": ["a", "b"],
          "idx2": ["b", "b"], "cats2": ["a", "b"]}),
        ("ordered categorical indexes",
         False,
         {"idx1": ["a", "a"], "cats1": ["a", "b"],
          "idx2": ["b", "b"], "cats2": ["b", "a"], "ordered": True}),
        ("plain object indexes",
         False,
         {"idx1": ["a", "a"], "cats1": None,
          "idx2": ["b", "b"], "cats2": None}),
    ]


def observed(p):
    import pandas as pd
    ordered = p.get("ordered", False)
    frames = []
    for i in (1, 2, 3):
        if "idx%d" % i not in p:
            continue
        cats = p["cats%d" % i]
        if cats is None:
            index = pd.Index(p["idx%d" % i])
        else:
            index = pd.CategoricalIndex(p["idx%d" % i], categories=cats, ordered=ordered)
        frames.append(pd.DataFrame({"A": [i] * len(index)}, index=index))
    out = pd.concat(frames)
    return [str(v) for v in out.index.tolist()]


def expected(p):
    # pd.concat stacks the frames in order and keeps each frame's own index labels;
    # the labels of the result are simply the concatenation of the input labels.
    labels = []
    for i in (1, 2, 3):
        if "idx%d" % i in p:
            labels.extend(p["idx%d" % i])
    return labels
