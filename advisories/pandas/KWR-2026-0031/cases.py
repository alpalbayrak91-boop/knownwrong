"""DataFrame.sort_index ignores ascending=[False] when level selects a single-level index."""


def cases():
    return [
        ("integer index, descending list", True,
         {"index": [3, 1, 2], "level": ["a"], "ascending": [False]}),
        ("string index, descending list", True,
         {"index": ["b", "c", "a"], "level": ["a"], "ascending": [False]}),
        ("float index, descending list", True,
         {"index": [2.5, 0.5, 1.5], "level": ["a"], "ascending": [False]}),
        ("plain False instead of a list", False,
         {"index": [3, 1, 2], "level": ["a"], "ascending": False}),
        ("one-element list requesting ascending order", False,
         {"index": [3, 1, 2], "level": ["a"], "ascending": [True]}),
        ("plain True instead of a list", False,
         {"index": ["b", "c", "a"], "level": ["a"], "ascending": True}),
    ]


def observed(p):
    import pandas as pd
    index = pd.Index(p["index"], name="a")
    df = pd.DataFrame({"v": list(range(len(p["index"])))}, index=index)
    out = df.sort_index(level=p["level"], ascending=p["ascending"])
    return out.index.tolist()


def expected(p):
    # The documented ascending argument says "Sort ascending vs. descending."
    # For one requested level, a one-element list supplies that level's direction,
    # so [False] means the same descending order as the plain bool False.
    ascending = p["ascending"]
    if isinstance(ascending, list):
        ascending = ascending[0]
    return sorted(p["index"], reverse=not ascending)
