"""pandas Series.memory_usage(deep=True) omits data held by dtype='string'."""


def cases():
    return [
        ("string, three short strings", True, {"values": ["a", "b", "c"], "dtype": "string", "deep": True}),
        ("string, longer strings", True, {"values": ["alpha", "beta", "gamma"], "dtype": "string", "deep": True}),
        ("string, with a missing value", True, {"values": ["hello", None, "world"], "dtype": "string", "deep": True}),
        ("object, deep counts the strings", False, {"values": ["a", "b", "c"], "dtype": "object", "deep": True}),
        ("object, longer strings", False, {"values": ["alpha", "beta", "gamma"], "dtype": "object", "deep": True}),
        ("int64, deep equals shallow", False, {"values": [1, 2, 3], "dtype": "int64", "deep": True}),
    ]


def observed(p):
    import pandas as pd

    s = pd.Series(p["values"], dtype=p["dtype"])
    # Exclude the index and compare measurements rather than relying on
    # platform-specific absolute byte counts.
    shallow = s.memory_usage(index=False, deep=False)
    measured = s.memory_usage(index=False, deep=p["deep"])
    return bool(measured > shallow)


def expected(p):
    # pandas documents deep=True as "introspect the data deeply by interrogating
    # object dtypes for system-level memory consumption". Consequently, a deep
    # measurement of an object or string array containing Python str objects
    # must exceed its shallow measurement. Shallow calls and numeric buffers
    # have no referenced string objects to add.
    string_count = sum(isinstance(value, str) for value in p["values"])
    return bool(
        p["deep"]
        and p["dtype"] in ("object", "string")
        and string_count > 0
    )
