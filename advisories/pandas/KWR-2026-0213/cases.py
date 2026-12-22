"""DataFrame.join(list_of_frames, how='outer') leaves the index unsorted."""


def cases():
    return [
        ("a.join([b, c]) outer, descending index", True,
         {"how": "outer", "sort": False,
          "a": {"index": [3, 2, 1, 0], "cols": ["x", "y"]},
          "others": [{"index": [3, 1], "cols": ["z"]},
                     {"index": [3, 1], "cols": ["w"]}]}),
        ("b.join([a, c]) outer, partial overlap", True,
         {"how": "outer", "sort": False,
          "a": {"index": [3, 1], "cols": ["x"]},
          "others": [{"index": [3, 2, 1, 0], "cols": ["y", "z"]},
                     {"index": [3, 1], "cols": ["w"]}]}),
        ("outer join of two others, string index", True,
         {"how": "outer", "sort": False,
          "a": {"index": ["c", "a"], "cols": ["x"]},
          "others": [{"index": ["b", "a"], "cols": ["y"]},
                     {"index": ["d", "c"], "cols": ["z"]}]}),
        ("same unsorted outer join, explicit sort=True", False,
         {"how": "outer", "sort": True,
          "a": {"index": [3, 2, 1, 0], "cols": ["x", "y"]},
          "others": [{"index": [3, 1], "cols": ["z"]},
                     {"index": [3, 1], "cols": ["w"]}]}),
        ("list of frames, inner join", False,
         {"how": "inner", "sort": False,
          "a": {"index": [3, 2, 1, 0], "cols": ["x", "y"]},
          "others": [{"index": [3, 1], "cols": ["z"]},
                     {"index": [3, 1], "cols": ["w"]}]}),
        ("list outer join, first-seen union already sorted", False,
         {"how": "outer", "sort": False,
          "a": {"index": [0, 1, 2, 3], "cols": ["x", "y"]},
          "others": [{"index": [1, 3], "cols": ["z"]},
                     {"index": [1, 3], "cols": ["w"]}]}),
    ]


def observed(p):
    import pandas as pd

    frame = pd.DataFrame(
        1.0, index=p["a"]["index"], columns=p["a"]["cols"]
    )
    others = [
        pd.DataFrame(2.0, index=o["index"], columns=o["cols"])
        for o in p["others"]
    ]
    result = frame.join(others, how=p["how"], sort=p["sort"])
    return [str(label) for label in result.index]


def expected(p):
    # The DataFrame.join docstring defines outer join as: "form union of
    # calling frame's index ... with other's index, and sort it
    # lexicographically."  Inner join instead forms the intersection while
    # "preserving the order of the calling's one".
    sets = [set(p["a"]["index"])] + [
        set(o["index"]) for o in p["others"]
    ]
    if p["how"] == "inner":
        common = set.intersection(*sets)
        labels = [label for label in p["a"]["index"] if label in common]
    else:
        labels = sorted(set.union(*sets))
    return [str(label) for label in labels]
