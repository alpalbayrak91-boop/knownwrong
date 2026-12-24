"""pandas Series/Index.str.match on PyArrow-backed string dtypes fails to anchor the whole alternation."""
import re


def cases():
    return [
        ("Series string[pyarrow], ^foo|bar", True,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["xbar", "bar", "foo", "xfoo"], "pat": r"^foo|bar", "case": True}),
        ("Index string[pyarrow], ^a|b", True,
         {"api": "index", "dtype": "string[pyarrow]", "values": ["cab", "ab", "b", "zzz"], "pat": r"^a|b", "case": True}),
        ("Series ArrowDtype(string), ^(foo)|bar", True,
         {"api": "series", "dtype": "arrow_string", "values": ["xbar", "bar", "foo", "xfoo"], "pat": r"^(foo)|bar", "case": True}),
        ("Series string[pyarrow], case=False", True,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["XBAR", "BAR", "FOO"], "pat": r"^foo|bar", "case": False}),
        ("grouped alternation is anchored", False,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["xbar", "bar", "foo", "xfoo"], "pat": r"^(?:foo|bar)", "case": True}),
        ("no leading caret is wrapped by pandas", False,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["xbar", "bar", "foo", "xfoo"], "pat": r"foo|bar", "case": True}),
        ("anchor on both branches", False,
         {"api": "index", "dtype": "string[pyarrow]", "values": ["xbar", "bar", "foo", "xfoo"], "pat": r"^foo|^bar", "case": True}),
        ("object dtype is unaffected", False,
         {"api": "series", "dtype": "object", "values": ["xbar", "bar", "foo", "xfoo"], "pat": r"^foo|bar", "case": True}),
    ]


def _make_obj(p):
    import pandas as pd
    import pyarrow as pa

    dtype = pd.ArrowDtype(pa.string()) if p["dtype"] == "arrow_string" else p["dtype"]
    if p.get("api", "series") == "index":
        return pd.Index(p["values"], dtype=dtype)
    return pd.Series(p["values"], dtype=dtype)


def observed(p):
    obj = _make_obj(p)
    return [bool(v) for v in obj.str.match(p["pat"], case=p.get("case", True)).tolist()]


def expected(p):
    flags = 0 if p.get("case", True) else re.IGNORECASE
    return [re.match(p["pat"], v, flags=flags) is not None for v in p["values"]]
