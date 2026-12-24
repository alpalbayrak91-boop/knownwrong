"""pandas Series/DataFrame.memory_usage(deep=True) omits element sizes for dtype='string'."""


def cases():
    return [
        ("Series, string dtype, short strings", True,
         {"api": "series", "values": ["a", "b", "c"], "dtype": "string", "deep": True}),
        ("DataFrame, string dtype, longer strings", True,
         {"api": "dataframe", "values": ["alpha", "beta", "gamma"], "dtype": "string", "deep": True}),
        ("Series, string dtype, with NA", True,
         {"api": "series", "values": ["hello", None, "world"], "dtype": "string", "deep": True}),
        ("DataFrame, string dtype, all NA", True,
         {"api": "dataframe", "values": [None, None], "dtype": "string", "deep": True}),
        ("Series, string dtype, empty", False,
         {"api": "series", "values": [], "dtype": "string", "deep": True}),
        ("Series, string dtype, deep=False", False,
         {"api": "series", "values": ["a", "b", "c"], "dtype": "string", "deep": False}),
        ("Series, object dtype, deep counts strings", False,
         {"api": "series", "values": ["a", "b", "c"], "dtype": "object", "deep": True}),
        ("DataFrame, int64 dtype, deep equals shallow", False,
         {"api": "dataframe", "values": [1, 2, 3], "dtype": "int64", "deep": True}),
    ]


def observed(p):
    import pandas as pd

    api = p.get("api", "series")
    s = pd.Series(p["values"], dtype=p["dtype"])
    if api == "series":
        shallow = s.memory_usage(index=False, deep=False)
        measured = s.memory_usage(index=False, deep=p["deep"])
    elif api == "dataframe":
        df = pd.DataFrame({"a": s})
        shallow = df.memory_usage(index=False, deep=False)["a"]
        measured = df.memory_usage(index=False, deep=p["deep"])["a"]
    else:
        raise ValueError(api)
    return bool(measured > shallow)


def expected(p):
    return bool(
        p["deep"]
        and p["dtype"] in ("object", "string")
        and len(p["values"]) > 0
    )
