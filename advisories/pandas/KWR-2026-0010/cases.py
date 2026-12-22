"""pandas isin treats tuples containing distinct NaN objects as unequal."""


def cases():
    return [
        ("tuple with distinct nan", True, {"values": [("a", "nan"), ("b", 1)], "comps": [("a", "nan")]}),
        ("two tuples with distinct nan", True, {"values": [("x", "nan"), ("y", "nan")], "comps": [("y", "nan")]}),
        ("nan in second position", True, {"values": [(1, "nan"), (2, 3)], "comps": [(1, "nan")]}),
        ("same nan object", False, {"values": [("a", "same"), ("b", 1)], "comps": [("a", "same")]}),
        ("no nan in tuple", False, {"values": [("a", 1), ("b", 2)], "comps": [("a", 1)]}),
        ("plain nan values", False, {"values": ["nan", 1.0], "comps": ["nan"]}),
        ("tuple differs in other element", False, {"values": [("a", "nan"), ("b", 1)], "comps": [("c", "nan")]}),
    ]


def observed(p):
    import pandas as pd

    shared = float("nan")

    def make(x):
        if x == "nan":
            return float("nan")
        if x == "same":
            return shared
        return x

    values = [tuple(make(v) for v in t) if isinstance(t, tuple) else make(t) for t in p["values"]]
    comps = [tuple(make(v) for v in t) if isinstance(t, tuple) else make(t) for t in p["comps"]]
    return [bool(x) for x in pd.Series(values).isin(comps).tolist()]


def expected(p):
    # pandas documents that isin treats NaN as matching NaN (all NaNs are one equivalence
    # class, as for float values). So a tuple matches when it has the same length and each
    # element is equal, with NaN considered equal to NaN.
    def same_elem(a, b):
        if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
            return True
        return a == b

    def same_tuple(a, b):
        return len(a) == len(b) and all(same_elem(x, y) for x, y in zip(a, b))

    def norm(x):
        return float("nan") if x == "nan" else x

    values = [tuple(norm(v) for v in t) if isinstance(t, tuple) else norm(t) for t in p["values"]]
    comps = [tuple(norm(v) for v in t) if isinstance(t, tuple) else norm(t) for t in p["comps"]]

    out = []
    for v in values:
        hit = False
        for c in comps:
            if isinstance(v, tuple) and isinstance(c, tuple):
                hit = same_tuple(v, c)
            else:
                hit = same_elem(v, c)
            if hit:
                break
        out.append(hit)
    return out
