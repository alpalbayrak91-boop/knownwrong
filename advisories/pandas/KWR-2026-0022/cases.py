"""DataFrameGroupBy.transform(engine='numba') reorders results by index when the index is not increasing."""


def cases():
    return [
        ("reversed index, identity transform", True,
         {"vals": [0, 1, 2, 3], "group": [0, 1, 0, 1], "index": [3, 2, 1, 0]}),
        ("shuffled index, identity transform", True,
         {"vals": [10, 20, 30, 40, 50], "group": [0, 0, 1, 1, 0], "index": [4, 1, 3, 0, 2]}),
        ("reversed index, doubling transform", True,
         {"vals": [1, 2, 3, 4], "group": [1, 0, 1, 0], "index": [3, 2, 1, 0]}),
        ("increasing index, identity transform", False,
         {"vals": [0, 1, 2, 3], "group": [0, 1, 0, 1], "index": [0, 1, 2, 3]}),
        ("increasing index, doubling transform", False,
         {"vals": [1, 2, 3, 4], "group": [1, 0, 1, 0], "index": [0, 1, 2, 3]}),
        ("reversed index, default engine", False,
         {"vals": [0, 1, 2, 3], "group": [0, 1, 0, 1], "index": [3, 2, 1, 0], "engine": "cython"}),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame({"vals": p["vals"], "group": p["group"]}, index=p["index"])
    engine = p.get("engine", "numba")

    if engine == "numba":
        # The numba engine passes (values, index) to the user function.
        def foo(values, index):
            return values
    else:
        # The default engine passes only the group's values.
        def foo(values):
            return values

    res = df.groupby("group")["vals"].transform(foo, engine=engine)
    # Report the values in the order of the original rows (by position), not by label.
    return [float(v) for v in res.to_numpy()]


def expected(p):
    # transform with an identity function must return, for every row, the value of that row:
    # the result is aligned with the input DataFrame's rows, so position i holds vals[i].
    return [float(v) for v in p["vals"]]
