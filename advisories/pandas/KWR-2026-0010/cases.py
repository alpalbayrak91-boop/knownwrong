"""pandas isin treats tuples or complex values containing NaN as unequal (GH#41836)."""


def cases():
    return [
        ("tuple with distinct nan", True,
         {"api": "series", "values": [("a", "nan"), ("b", 1)], "comps": [("a", "nan")]}),
        ("two tuples with distinct nan", True,
         {"api": "series", "values": [("x", "nan"), ("y", "nan")], "comps": [("y", "nan")]}),
        ("nan in first position", True,
         {"api": "series", "values": [("nan", 1), (2, 3)], "comps": [("nan", 1)]}),
        ("MultiIndex.isin with shared nan on float level", True,
         {"api": "multiindex", "values": [("a", "same"), ("b", 1.0)], "comps": [("a", "same")]}),
        ("MultiIndex.isin with distinct nan", True,
         {"api": "multiindex", "values": [("a", "nan"), ("b", 1.0)], "comps": [("a", "nan")]}),
        ("Series.isin complex with nan", True,
         {"api": "series", "values": [("cplx", "nan", 1.0), ("cplx", 2.0, 3.0)], "comps": [("cplx", "nan", 1.0)]}),
        ("same nan object on Series.isin", False,
         {"api": "series", "values": [("a", "same"), ("b", 1)], "comps": [("a", "same")]}),
        ("no nan in tuple", False,
         {"api": "series", "values": [("a", 1), ("b", 2)], "comps": [("a", 1)]}),
        ("plain nan values", False,
         {"api": "series", "values": ["nan", 1.0], "comps": ["nan"]}),
        ("tuple differs in other element", False,
         {"api": "series", "values": [("a", "nan"), ("b", 1)], "comps": [("c", "nan")]}),
    ]


def _materialize(x, shared):
    if x == "nan":
        return float("nan")
    if x == "same":
        return shared
    if isinstance(x, tuple):
        if len(x) == 3 and x[0] == "cplx":
            re = _materialize(x[1], shared)
            im = _materialize(x[2], shared)
            return complex(re, im)
        return tuple(_materialize(v, shared) for v in x)
    return x


def _sentinelize(x):
    if isinstance(x, float) and x != x:
        return ("__NAN__",)
    if isinstance(x, complex):
        re = ("__NAN__",) if x.real != x.real else x.real
        im = ("__NAN__",) if x.imag != x.imag else x.imag
        return ("__CPLX__", re, im)
    if isinstance(x, tuple):
        return tuple(_sentinelize(v) for v in x)
    return x


def observed(p):
    import pandas as pd

    shared = float("nan")
    values = [_materialize(v, shared) for v in p["values"]]
    comps = [_materialize(v, shared) for v in p["comps"]]
    api = p.get("api", "series")
    if api == "index":
        return [bool(x) for x in pd.Index(values, dtype=object, tupleize_cols=False).isin(comps).tolist()]
    if api == "multiindex":
        return [bool(x) for x in pd.MultiIndex.from_tuples(values).isin(comps).tolist()]
    if api == "dataframe":
        return [bool(x) for x in pd.DataFrame({"a": pd.Series(values, dtype=object)}).isin(comps)["a"].tolist()]
    return [bool(x) for x in pd.Series(values, dtype=object).isin(comps).tolist()]


def expected(p):
    shared = float("nan")
    values = [_sentinelize(_materialize(v, shared)) for v in p["values"]]
    comps = {_sentinelize(_materialize(v, shared)) for v in p["comps"]}
    return [v in comps for v in values]
