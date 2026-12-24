"""GroupBy.transform(func, engine='numba') reorders results by index when the index is not increasing."""


def cases():
    return [
        ("SeriesGroupBy reversed index, UDF", True,
         {"target": "series", "func": "udf_id", "vals": [10.0, 20.0, 30.0, 40.0], "group": [0, 1, 0, 1], "index": [3, 2, 1, 0], "engine": "numba", "sort": True}),
        ("DataFrameGroupBy shuffled index, UDF", True,
         {"target": "frame", "func": "udf_id", "vals": [10.0, 20.0, 30.0, 40.0, 50.0], "group": [0, 0, 1, 1, 0], "index": [4, 1, 3, 0, 2], "engine": "numba", "sort": True}),
        ("SeriesGroupBy reversed index, UDF double", True,
         {"target": "series", "func": "udf_double", "vals": [1.0, 2.0, 3.0, 4.0], "group": [1, 0, 1, 0], "index": [3, 2, 1, 0], "engine": "numba", "sort": False}),
        ("SeriesGroupBy increasing index, UDF", False,
         {"target": "series", "func": "udf_id", "vals": [10.0, 20.0, 30.0, 40.0], "group": [0, 1, 0, 1], "index": [0, 1, 2, 3], "engine": "numba", "sort": True}),
        ("SeriesGroupBy reversed index, built-in sum", False,
         {"target": "series", "func": "sum", "vals": [10.0, 20.0, 30.0, 40.0], "group": [0, 1, 0, 1], "index": [3, 2, 1, 0], "engine": "numba", "sort": True}),
        ("DataFrameGroupBy reversed index, default engine", False,
         {"target": "frame", "func": "udf_id", "vals": [10.0, 20.0, 30.0, 40.0], "group": [0, 1, 0, 1], "index": [3, 2, 1, 0], "engine": "cython", "sort": True}),
    ]


def _udf_numba_id(values, index):
    return values


def _udf_numba_double(values, index):
    return values * 2.0


def _udf_py_id(values):
    return values


def _udf_py_double(values):
    return values * 2.0


def observed(p):
    import pandas as pd

    df = pd.DataFrame({"vals": p["vals"], "group": p["group"]}, index=p["index"])
    gb = df.groupby("group", sort=p.get("sort", True))
    target = gb["vals"] if p.get("target", "series") == "series" else gb
    engine = p.get("engine", "numba")
    fn = p.get("func", "udf_id")
    if fn == "sum":
        res = target.transform("sum", engine=engine)
    elif engine == "numba":
        f = _udf_numba_id if fn == "udf_id" else _udf_numba_double
        res = target.transform(f, engine="numba")
    else:
        f = _udf_py_id if fn == "udf_id" else _udf_py_double
        res = target.transform(f)
    if isinstance(res, pd.DataFrame):
        return [float(v) for v in res["vals"].to_numpy()]
    return [float(v) for v in res.to_numpy()]


def expected(p):
    fn = p.get("func", "udf_id")
    vals = p["vals"]
    if fn == "udf_id":
        return [float(v) for v in vals]
    if fn == "udf_double":
        return [float(v) * 2.0 for v in vals]
    sums = {}
    for g, v in zip(p["group"], vals):
        sums[g] = sums.get(g, 0.0) + float(v)
    return [sums[g] for g in p["group"]]
